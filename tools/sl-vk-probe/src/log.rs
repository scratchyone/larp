use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

static FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);
static VERBOSE: AtomicBool = AtomicBool::new(false);
static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

pub fn open(path: &std::path::Path, verbose: bool) {
    START.get_or_init(std::time::Instant::now);
    VERBOSE.store(verbose, Ordering::Relaxed);
    *FILE.lock().unwrap() = std::fs::File::create(path).ok();
}

pub fn verbose() -> bool {
    VERBOSE.load(Ordering::Relaxed)
}

pub fn line(s: &str) {
    let t = START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64();
    let l = format!("[{t:8.3}] {s}");
    println!("{l}");
    if let Some(f) = FILE.lock().unwrap().as_mut() {
        let _ = writeln!(f, "{l}");
        let _ = f.flush();
    }
}

#[macro_export]
macro_rules! say {
    ($($t:tt)*) => { $crate::log::line(&format!($($t)*)) };
}
