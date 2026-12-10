//! The one timeline both APIs share: an `ID3D12Fence` created shared, imported
//! into Vulkan as a timeline semaphore (`VK_KHR_external_semaphore_win32`,
//! `D3D12_FENCE_BIT`). A Vulkan dispatch between D3D12 work is ordered on the
//! GPU alone:
//!
//! 1. the D3D12 queue signals `n` behind the work before the dispatch,
//! 2. the Vulkan compute queue waits for `n`, runs, and signals `n + 1`,
//! 3. the D3D12 queue waits for `n + 1` before the work after it.
//!
//! No CPU wait is in that chain. The values only ever grow: a timeline that
//! is signalled a smaller value than it holds is undefined behaviour on both
//! APIs, so [`Timeline`] hands out values and checks every value read back.

use std::fmt;

/// The values of one hand-off to Vulkan and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handoff {
    /// D3D12 signals this behind the work before; Vulkan waits for it.
    pub d3d12_signal: u64,
    /// Vulkan signals this behind its dispatches; D3D12 waits for it.
    pub vk_signal: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TimelineError {
    /// A completed value read back below one read before.
    WentBack { was: u64, now: u64 },
    /// A completed value beyond any value handed out (someone else signals
    /// the fence, or the device was lost: D3D12 reads `u64::MAX` then).
    Ahead { issued: u64, now: u64 },
    /// No values left.
    Exhausted,
}

impl fmt::Display for TimelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WentBack { was, now } => {
                write!(f, "the shared timeline went back from {was} to {now}")
            }
            Self::Ahead { issued, now } => write!(
                f,
                "the shared timeline reads {now}, beyond the {issued} handed out"
            ),
            Self::Exhausted => write!(f, "the shared timeline has no values left"),
        }
    }
}

impl std::error::Error for TimelineError {}

/// Hands out the shared fence's values and checks what the GPU reports.
#[derive(Debug, Clone)]
pub struct Timeline {
    issued: u64,
    completed: u64,
}

impl Timeline {
    /// A timeline whose fence holds `start` (the value it was created with).
    pub fn new(start: u64) -> Self {
        Self {
            issued: start,
            completed: start,
        }
    }

    /// The next hand-off's values, both above every value handed out before.
    pub fn handoff(&mut self) -> Result<Handoff, TimelineError> {
        let d3d12_signal = self.issued.checked_add(1).ok_or(TimelineError::Exhausted)?;
        let vk_signal = d3d12_signal
            .checked_add(1)
            .ok_or(TimelineError::Exhausted)?;
        // `u64::MAX` is what D3D12 fences read after a device removal: never hand it out.
        if vk_signal == u64::MAX {
            return Err(TimelineError::Exhausted);
        }
        self.issued = vk_signal;
        Ok(Handoff {
            d3d12_signal,
            vk_signal,
        })
    }

    /// Records the value the fence was read at.
    pub fn observe(&mut self, now: u64) -> Result<(), TimelineError> {
        if now < self.completed {
            return Err(TimelineError::WentBack {
                was: self.completed,
                now,
            });
        }
        if now > self.issued {
            return Err(TimelineError::Ahead {
                issued: self.issued,
                now,
            });
        }
        self.completed = now;
        Ok(())
    }

    /// The last value handed out.
    pub fn issued(&self) -> u64 {
        self.issued
    }

    /// The last value read back.
    pub fn completed(&self) -> u64 {
        self.completed
    }

    /// Whether `value` is known to be reached.
    pub fn reached(&self, value: u64) -> bool {
        value <= self.completed
    }

    /// Values handed out and not yet seen reached.
    pub fn pending(&self) -> u64 {
        self.issued - self.completed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handoffs_are_strictly_increasing_and_interleave() {
        let mut t = Timeline::new(0);
        let mut last = 0;
        for _ in 0..1000 {
            let h = t.handoff().unwrap();
            // D3D12 signals first, Vulkan signals after it waited for it.
            assert_eq!(h.d3d12_signal, last + 1);
            assert_eq!(h.vk_signal, h.d3d12_signal + 1);
            last = h.vk_signal;
        }
        assert_eq!(t.issued(), 2000);
        assert_eq!(t.pending(), 2000);
    }

    #[test]
    fn completed_values_only_grow_and_stay_within_what_was_issued() {
        let mut t = Timeline::new(10);
        let a = t.handoff().unwrap();
        let b = t.handoff().unwrap();
        assert_eq!((a.d3d12_signal, a.vk_signal, b.vk_signal), (11, 12, 14));
        t.observe(10).unwrap();
        t.observe(12).unwrap();
        assert!(t.reached(a.vk_signal));
        assert!(!t.reached(b.d3d12_signal));
        assert_eq!(
            t.observe(11),
            Err(TimelineError::WentBack { was: 12, now: 11 })
        );
        assert_eq!(
            t.observe(15),
            Err(TimelineError::Ahead {
                issued: 14,
                now: 15
            })
        );
        // A removed D3D12 device reads u64::MAX: never mistaken for done.
        assert!(matches!(
            t.observe(u64::MAX),
            Err(TimelineError::Ahead { .. })
        ));
        t.observe(14).unwrap();
        assert_eq!(t.pending(), 0);
    }

    #[test]
    fn the_timeline_never_hands_out_the_device_removed_value() {
        let mut t = Timeline::new(u64::MAX - 4);
        let h = t.handoff().unwrap();
        assert_eq!(h.vk_signal, u64::MAX - 2);
        assert_eq!(t.handoff(), Err(TimelineError::Exhausted));
        assert_eq!(
            t.issued(),
            u64::MAX - 2,
            "a refused hand-off takes no values"
        );
        let mut full = Timeline::new(u64::MAX);
        assert_eq!(full.handoff(), Err(TimelineError::Exhausted));
    }
}
