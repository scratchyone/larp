//! The copy sender's line ([`Sender`]) without a host: the order batches
//! are sent in and the copy fence values they signal, and what [`drain`]
//! waits for.

use super::{Sender, send_catching};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn leak<J>() -> &'static Sender<J> {
    Box::leak(Box::new(Sender::new()))
}

/// The copy fence as the sender drives it: each batch signals the value
/// reserved for it, and a fence only moves forward.
#[derive(Default)]
struct Fence {
    signalled: AtomicU64,
    order: Mutex<Vec<u64>>,
}

impl Fence {
    fn signal(&self, value: u64) {
        let was = self.signalled.swap(value, Ordering::AcqRel);
        assert!(
            value > was,
            "the copy fence went from {was} back to {value}"
        );
        self.order.lock().unwrap().push(value);
    }
}

#[test]
fn copy_sender_signals_reserved_values_in_the_order_taken() {
    let s = leak::<u64>();
    let fence = Arc::new(Fence::default());
    let f = Arc::clone(&fence);
    std::thread::spawn(move || s.run(move |value| f.signal(value)));

    // As `Host::small_and_heap_send`: reserve the next value, then hand it over.
    let sent = AtomicU64::new(0);
    for _ in 0..2_000 {
        let value = sent.fetch_add(1, Ordering::AcqRel) + 1;
        s.push(value);
    }
    s.drain(|| ());

    assert_eq!(fence.signalled.load(Ordering::Acquire), 2_000);
    assert_eq!(
        *fence.order.lock().unwrap(),
        (1..=2_000).collect::<Vec<_>>()
    );
}

#[test]
fn copy_sender_drain_waits_for_the_batch_being_sent() {
    let s = leak::<u64>();
    let (started_tx, started) = mpsc::channel();
    let (release, release_rx) = mpsc::channel::<()>();
    let done = Arc::new(AtomicBool::new(false));
    let d = Arc::clone(&done);
    std::thread::spawn(move || {
        s.run(move |_| {
            started_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            d.store(true, Ordering::Release);
        })
    });

    s.push(1);
    started
        .recv_timeout(Duration::from_secs(10))
        .expect("the sender took the batch");
    // The batch has left the line but is not sent: a drain must still wait.
    let (drained_tx, drained) = mpsc::channel();
    let waited = Arc::new(AtomicBool::new(false));
    let w = Arc::clone(&waited);
    let dd = Arc::clone(&done);
    std::thread::spawn(move || {
        s.drain(|| w.store(true, Ordering::Release));
        drained_tx.send(dd.load(Ordering::Acquire)).unwrap();
    });
    assert!(
        drained.recv_timeout(Duration::from_millis(200)).is_err(),
        "drain returned while a batch was being sent"
    );
    release.send(()).unwrap();
    let sent_before_return = drained
        .recv_timeout(Duration::from_secs(10))
        .expect("drain returned after the send");
    assert!(
        sent_before_return,
        "drain returned before the batch's send finished"
    );
    assert!(
        waited.load(Ordering::Acquire),
        "a drain that waited ran its timer"
    );
}

#[test]
fn copy_sender_drain_with_nothing_handed_over_returns_at_once() {
    // No sender thread: a drain that waited would never return.
    let s = leak::<u64>();
    let mut timed = false;
    s.drain(|| timed = true);
    assert!(!timed, "an idle drain started its timer");
}

#[test]
fn copy_sender_drain_covers_batches_from_several_threads() {
    let s = leak::<u64>();
    let fence = Arc::new(Fence::default());
    let f = Arc::clone(&fence);
    std::thread::spawn(move || s.run(move |value| f.signal(value)));

    // Reservation and hand-over together, as under the submission lock.
    let reserve = Arc::new(Mutex::new(0u64));
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let reserve = Arc::clone(&reserve);
            std::thread::spawn(move || {
                for _ in 0..250 {
                    let mut next = reserve.lock().unwrap();
                    *next += 1;
                    s.push(*next);
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    s.drain(|| ());
    assert_eq!(fence.signalled.load(Ordering::Acquire), 1_000);
    assert_eq!(fence.order.lock().unwrap().len(), 1_000);
}

/// A panic while sending a batch reaches the failure (which ends the
/// process) with its text, instead of killing only the sender thread and
/// leaving the batch pending for a `drain` that would never return.
#[test]
fn copy_sender_panic_reaches_the_failure_with_its_text() {
    let failed = Mutex::new(None);
    send_catching(7u64, |_| panic!("batch {} lost", 7), |what| *failed.lock().unwrap() = Some(what));
    assert_eq!(failed.lock().unwrap().as_deref(), Some("batch 7 lost"));

    let failed = Mutex::new(None);
    send_catching(1u64, |_| std::panic::panic_any("plain"), |what| *failed.lock().unwrap() = Some(what));
    assert_eq!(failed.lock().unwrap().as_deref(), Some("plain"));

    let called = AtomicBool::new(false);
    let sent = AtomicU64::new(0);
    send_catching(3u64, |v| sent.store(v, Ordering::Relaxed), |_| called.store(true, Ordering::Relaxed));
    assert_eq!(sent.load(Ordering::Relaxed), 3);
    assert!(!called.load(Ordering::Relaxed), "a batch sent without a panic is no failure");
}
