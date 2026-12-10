//! Card time: ticks per second and valid bits per queue, and the
//! calibration pairs that put two queues' timestamps on the CPU's clock
//! (gpuprof's report, `on_cpu_clock`).

use larp_rhi::{Device, QueueKind};

/// What gpuprof's report needs of the card's clocks, read once per capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clocks {
    /// Ticks per second of each queue (`QueueKind` order); 0 where it takes none.
    pub hz: [u64; 3],
    /// Bits of a value that count, per queue.
    pub bits: [u32; 3],
    /// One `(card ticks, CPU ticks)` reading per queue, taken together.
    pub calibration: [Option<(u64, u64)>; 3],
}

impl Clocks {
    pub fn read<D: Device>(dev: &D) -> Clocks {
        let caps = dev.caps();
        Clocks {
            hz: caps.timestamp_hz,
            bits: caps.timestamp_bits,
            calibration: QueueKind::ALL.map(|q| if caps.queues[q as usize] { dev.calibrate(q) } else { None }),
        }
    }

    /// The mask of `queue`'s valid bits.
    pub const fn mask(&self, queue: QueueKind) -> u64 {
        mask(self.bits[queue as usize])
    }
}

/// The mask of `bits` valid low bits (all for 64 or more; none for 0).
pub const fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    }
}

/// Ticks between two masked values of a counter of `bits` bits, across one wrap.
pub const fn elapsed(from: u64, to: u64, bits: u32) -> u64 {
    to.wrapping_sub(from) & mask(bits)
}

/// `ticks` at `hz` in milliseconds.
pub fn ms(ticks: u64, hz: u64) -> f64 {
    ticks as f64 * 1e3 / hz.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_and_wraps() {
        assert_eq!(mask(64), u64::MAX);
        assert_eq!(mask(36), (1 << 36) - 1);
        assert_eq!(mask(0), 0);
        assert_eq!(elapsed(10, 25, 64), 15);
        // A 36-bit counter that wrapped between the two.
        assert_eq!(elapsed((1 << 36) - 5, 3, 36), 8);
        assert_eq!(ms(1_000_000, 1_000_000_000), 1.0);
    }
}
