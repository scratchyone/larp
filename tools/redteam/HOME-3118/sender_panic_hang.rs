// Synthetic repro: Sender<J> copied verbatim from crates/larp-gpu/src/host/copy_async.rs @ e8a90438.
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
include!("sender.rs");
fn main() {
    let s: &'static Sender<u64> = Box::leak(Box::new(Sender::new()));
    std::panic::set_hook(Box::new(|i| eprintln!("sender thread panicked: {i}")));
    std::thread::spawn(move || s.run(|v| if v == 2 { panic!("send failed on batch {v}") }));
    s.push(1); s.push(2); s.push(3);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || { s.drain(|| ()); tx.send(()).unwrap(); });
    match rx.recv_timeout(std::time::Duration::from_secs(3)) {
        Ok(()) => println!("drain returned"),
        Err(_) => { println!("HANG: drain() still blocked 3 s after the sender thread died (pending never reaches 0)"); std::process::exit(1) }
    }
}
