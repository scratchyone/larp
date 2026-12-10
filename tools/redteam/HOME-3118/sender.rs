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

