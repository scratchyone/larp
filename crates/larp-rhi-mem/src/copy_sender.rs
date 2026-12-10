//! The async copy sender (HOME-2977's `LARP_OPT_ASYNC_COPY`, on the RHI).
//!
//! The submit thread hands a batch of buffer copies over with
//! [`CopySender::send`], which reserves the batch's timeline value at once
//! and returns it: the graphics submission that needs the bytes waits on
//! that value on the card, so the submit thread never records a copy. A
//! FIFO thread plans the batch (joins copies that continue each other),
//! records it into a list on the copy queue, and submits it signalling the
//! reserved value. Values are signalled in the order they were reserved,
//! because one thread submits them all, each waiting on its predecessor's
//! value as well (a timeline must only go up).
//!
//! Every other user of the same timeline (mips, synchronous copy paths)
//! calls [`CopySender::reserve`], which drains the sender first, so its
//! own submission is behind every batch handed over before it.
//!
//! Lifetimes: a batch holds its buffers (`Arc`) until its list is reused,
//! which happens only once its value is reached.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::Result;
use larp_rhi::{CommandList, Device, QueueKind};

/// One buffer copy; the buffers stay alive until the copy has run.
pub struct BufferCopy<D: Device> {
    pub src: Arc<D::Buffer>,
    pub src_offset: u64,
    pub dst: Arc<D::Buffer>,
    pub dst_offset: u64,
    pub size: u64,
}

impl<D: Device> Clone for BufferCopy<D> {
    fn clone(&self) -> Self {
        BufferCopy {
            src: self.src.clone(),
            src_offset: self.src_offset,
            dst: self.dst.clone(),
            dst_offset: self.dst_offset,
            size: self.size,
        }
    }
}

/// The copy-run planning: copies in order, where one continues the one
/// before it (same buffers, both offsets right after it), joined into one.
/// Order is kept, so overlapping writes land as the title wrote them.
pub fn plan<D: Device>(copies: Vec<BufferCopy<D>>) -> Vec<BufferCopy<D>> {
    let mut out: Vec<BufferCopy<D>> = Vec::with_capacity(copies.len());
    for c in copies {
        if c.size == 0 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && Arc::ptr_eq(&last.src, &c.src)
            && Arc::ptr_eq(&last.dst, &c.dst)
            && last.src_offset + last.size == c.src_offset
            && last.dst_offset + last.size == c.dst_offset
        {
            last.size += c.size;
            continue;
        }
        out.push(c);
    }
    out
}

struct Job<D: Device> {
    copies: Vec<BufferCopy<D>>,
    value: u64,
    waits: Vec<(Arc<D::Timeline>, u64)>,
}

/// How far the sender is: the last value it reserved and the last it
/// submitted (or failed; then `error` says why).
struct Progress {
    reserved: u64,
    submitted: u64,
    error: Option<String>,
}

pub struct CopySender<D: Device> {
    queue: QueueKind,
    timeline: Arc<D::Timeline>,
    tx: Mutex<Option<Sender<Job<D>>>>,
    progress: Arc<(Mutex<Progress>, Condvar)>,
    thread: Mutex<Option<JoinHandle<()>>>,
    /// Copies sent and copies recorded after planning, since the start.
    counts: Arc<Mutex<(u64, u64)>>,
}

impl<D: Device> CopySender<D> {
    /// A sender on the device's copy queue (graphics where it has none),
    /// signalling `timeline`, whose value now is `start`.
    pub fn new(dev: Arc<D>, timeline: Arc<D::Timeline>, start: u64) -> Arc<Self> {
        let queue = if dev.caps().queues[QueueKind::Copy as usize] {
            QueueKind::Copy
        } else {
            QueueKind::Graphics
        };
        let (tx, rx) = channel::<Job<D>>();
        let progress = Arc::new((
            Mutex::new(Progress {
                reserved: start,
                submitted: start,
                error: None,
            }),
            Condvar::new(),
        ));
        let counts = Arc::new(Mutex::new((0, 0)));
        let thread = {
            let (dev, timeline, progress, counts) = (
                dev.clone(),
                timeline.clone(),
                progress.clone(),
                counts.clone(),
            );
            std::thread::Builder::new()
                .name("larp copy sender".into())
                .spawn(move || run(dev, queue, timeline, rx, progress, counts))
                .expect("copy sender thread")
        };
        Arc::new(CopySender {
            queue,
            timeline,
            tx: Mutex::new(Some(tx)),
            progress,
            thread: Mutex::new(Some(thread)),
            counts,
        })
    }

    pub fn queue(&self) -> QueueKind {
        self.queue
    }

    pub fn timeline(&self) -> &Arc<D::Timeline> {
        &self.timeline
    }

    /// Hands `copies` over; returns the value their submission signals.
    /// `waits`: what the copies must run after (e.g. a sparse send).
    pub fn send(&self, copies: Vec<BufferCopy<D>>, waits: Vec<(Arc<D::Timeline>, u64)>) -> u64 {
        // The reservation and the hand-over under one lock: the thread gets
        // the batches in the order of their values.
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        let value = {
            let mut p = self.progress.0.lock().unwrap_or_else(|e| e.into_inner());
            p.reserved += 1;
            p.reserved
        };
        self.counts.lock().unwrap_or_else(|e| e.into_inner()).0 += copies.len() as u64;
        if let Some(tx) = tx.as_ref() {
            let _ = tx.send(Job {
                copies,
                value,
                waits,
            });
        }
        value
    }

    /// Waits until everything handed over is submitted (not finished).
    pub fn drain(&self) -> Result<()> {
        let (m, cv) = &*self.progress;
        let mut p = m.lock().unwrap_or_else(|e| e.into_inner());
        while p.submitted < p.reserved && p.error.is_none() {
            p = cv.wait(p).unwrap_or_else(|e| e.into_inner());
        }
        match &p.error {
            Some(e) => anyhow::bail!("copy sender: {e}"),
            None => Ok(()),
        }
    }

    /// For another user of the timeline: drains the sender, then reserves
    /// the next value, which that user's own submission must signal (after
    /// waiting on the value before it).
    pub fn reserve(&self) -> Result<(u64, u64)> {
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        self.drain()?;
        let mut p = self.progress.0.lock().unwrap_or_else(|e| e.into_inner());
        let before = p.reserved;
        p.reserved += 1;
        p.submitted = p.reserved;
        drop(tx);
        Ok((before, p.reserved))
    }

    /// Copies sent, and recorded after planning.
    pub fn counts(&self) -> (u64, u64) {
        *self.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Stops the thread after it has submitted everything handed over.
    pub fn stop(&self) {
        self.tx.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(t) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = t.join();
        }
    }
}

impl<D: Device> Drop for CopySender<D> {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run<D: Device>(
    dev: Arc<D>,
    queue: QueueKind,
    timeline: Arc<D::Timeline>,
    rx: Receiver<Job<D>>,
    progress: Arc<(Mutex<Progress>, Condvar)>,
    counts: Arc<Mutex<(u64, u64)>>,
) {
    // Lists in flight with the value that frees them and the batch they hold.
    let mut flight: VecDeque<(u64, D::List, Vec<BufferCopy<D>>)> = VecDeque::new();
    while let Ok(job) = rx.recv() {
        let done = dev.timeline_value(&timeline);
        let mut list = match flight.front() {
            Some((v, ..)) if *v <= done => flight.pop_front().map(|(_, l, held)| {
                drop(held);
                l
            }),
            _ => None,
        };
        let result = (|| -> Result<()> {
            let mut l = match list.take() {
                Some(l) => l,
                None => dev.create_list(queue)?,
            };
            let copies = plan(job.copies);
            counts.lock().unwrap_or_else(|e| e.into_inner()).1 += copies.len() as u64;
            l.begin()?;
            for c in &copies {
                l.copy_buffer(&c.src, c.src_offset, &c.dst, c.dst_offset, c.size);
            }
            l.end()?;
            let mut waits: Vec<(&D::Timeline, u64)> =
                job.waits.iter().map(|(t, v)| (&**t, *v)).collect();
            // Some other user's reservation may sit between ours: wait on
            // the value right before this one, whoever signals it.
            let before = job.value - 1;
            if before > 0 {
                waits.push((&timeline, before));
            }
            dev.submit(queue, &[&l], &waits, &[(&timeline, job.value)])?;
            flight.push_back((job.value, l, copies));
            Ok(())
        })();
        let (m, cv) = &*progress;
        let mut p = m.lock().unwrap_or_else(|e| e.into_inner());
        match result {
            Ok(()) => p.submitted = p.submitted.max(job.value),
            Err(e) => p.error = Some(format!("{e:#}")),
        }
        cv.notify_all();
    }
    // Keep the batches alive until their copies have run.
    if let Some((v, ..)) = flight.back() {
        let _ = dev.wait_timeline(&timeline, *v, 10_000);
    }
}
