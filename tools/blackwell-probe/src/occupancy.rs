//! Offline SM occupancy model for GeForce Blackwell (SM_120, compute
//! capability 12.0: RTX 5070 Ti and the rest of the RTX 50 series).
//!
//! The rules are NVIDIA's own occupancy calculator (`cuda_occupancy.h`,
//! CUDA 12.9, the `computeMajor == 12` cases) plus the CC 12.x column of
//! the CUDA Programming Guide's "Features and Technical Specifications":
//!
//! - 65,536 32-bit registers per SM, split over 4 SM sub-partitions
//!   (16,384 each); registers go to whole warps in units of 256, so a warp
//!   holds `round_up(regs_per_thread * 32, 256)` registers.
//! - 48 resident warps (1,536 threads) and 24 resident thread blocks per SM.
//! - 255 registers per thread at most (the allocator's cap is 256; 255 is
//!   what a program can use).
//! - 100 KB of shared memory per SM (carve-outs of 0/8/16/32/64/100 KB),
//!   allocated in 128-byte units, plus 1 KB the driver reserves per block.
//! - A block's register check assumes its warps round up to a multiple of
//!   the 4 sub-partitions (`regsAssumedPerCTA`).
//!
//! Graphics stages without a thread group (vertex, pixel) are modelled per
//! warp: only the register file and the 48-warp cap bound them. The
//! fixed-function limits on graphics warps (attribute and primitive
//! buffers, pixel-shader input storage) are not modelled.

pub const WARP: u32 = 32;

#[derive(Clone, Copy, Debug)]
pub struct Arch {
    pub name: &'static str,
    pub max_warps_per_sm: u32,
    pub max_blocks_per_sm: u32,
    pub regs_per_sm: u32,
    pub regs_per_block: u32,
    pub max_regs_per_thread: u32,
    pub reg_alloc_unit: u32,
    pub sub_partitions: u32,
    pub smem_per_sm: u32,
    pub smem_per_block_optin: u32,
    pub smem_reserved_per_block: u32,
    pub smem_alloc_unit: u32,
}

pub const SM_120: Arch = Arch {
    name: "SM_120 (GeForce Blackwell, CC 12.0)",
    max_warps_per_sm: 48,
    max_blocks_per_sm: 24,
    regs_per_sm: 65_536,
    regs_per_block: 65_536,
    max_regs_per_thread: 255,
    reg_alloc_unit: 256,
    sub_partitions: 4,
    smem_per_sm: 100 * 1024,
    smem_per_block_optin: 99 * 1024,
    smem_reserved_per_block: 1024,
    smem_alloc_unit: 128,
};

/// What one thread group (or, for vertex/pixel work, one warp) needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    /// Registers per thread, as the driver allocated them.
    pub regs: u32,
    /// Threads per group; `None` for vertex/pixel work (warp granular).
    pub threads: Option<u32>,
    /// Group-shared bytes the shader declares.
    pub smem: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limiter {
    Registers,
    Warps,
    Blocks,
    SharedMemory,
    DoesNotFit,
}

impl Limiter {
    pub fn as_str(self) -> &'static str {
        match self {
            Limiter::Registers => "registers",
            Limiter::Warps => "warp slots",
            Limiter::Blocks => "block slots",
            Limiter::SharedMemory => "shared memory",
            Limiter::DoesNotFit => "does not fit",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Occupancy {
    pub warps_per_sm: u32,
    /// Resident groups per SM (`None` for warp-granular graphics work).
    pub blocks_per_sm: Option<u32>,
    pub limiter: Limiter,
    /// Registers one warp really holds (after the 256-register rounding).
    pub regs_per_warp: u32,
}

impl Occupancy {
    pub fn percent(&self, arch: &Arch) -> f64 {
        100.0 * self.warps_per_sm as f64 / arch.max_warps_per_sm as f64
    }
}

fn round_up(v: u32, unit: u32) -> u32 {
    v.div_ceil(unit) * unit
}

impl Arch {
    pub fn regs_per_warp(&self, regs: u32) -> u32 {
        round_up(regs * WARP, self.reg_alloc_unit)
    }

    /// Warps the register file holds at `regs` per thread, before any
    /// other limit.
    pub fn register_warps(&self, regs: u32) -> u32 {
        if regs == 0 {
            return u32::MAX;
        }
        let per_partition = self.regs_per_sm / self.sub_partitions;
        (per_partition / self.regs_per_warp(regs)) * self.sub_partitions
    }

    pub fn occupancy(&self, l: Launch) -> Occupancy {
        let regs_per_warp = self.regs_per_warp(l.regs);
        if l.regs > self.max_regs_per_thread {
            return Occupancy {
                warps_per_sm: 0,
                blocks_per_sm: Some(0),
                limiter: Limiter::DoesNotFit,
                regs_per_warp,
            };
        }
        let reg_warps = self.register_warps(l.regs);
        let Some(threads) = l.threads else {
            let (warps, limiter) = if reg_warps < self.max_warps_per_sm {
                (reg_warps, Limiter::Registers)
            } else {
                (self.max_warps_per_sm, Limiter::Warps)
            };
            return Occupancy {
                warps_per_sm: warps,
                blocks_per_sm: None,
                limiter,
                regs_per_warp,
            };
        };
        let warps_per_block = threads.max(1).div_ceil(WARP);
        let assumed = regs_per_warp as u64 * round_up(warps_per_block, self.sub_partitions) as u64;
        let allocated = regs_per_warp as u64 * warps_per_block as u64;
        let smem_alloc = round_up(l.smem + self.smem_reserved_per_block, self.smem_alloc_unit);
        if assumed > self.regs_per_block as u64
            || allocated > self.regs_per_block as u64
            || warps_per_block > self.max_warps_per_sm
            || smem_alloc > self.smem_per_block_optin + self.smem_reserved_per_block
        {
            return Occupancy {
                warps_per_sm: 0,
                blocks_per_sm: Some(0),
                limiter: Limiter::DoesNotFit,
                regs_per_warp,
            };
        }
        let by_regs = if l.regs == 0 {
            u32::MAX
        } else {
            reg_warps / warps_per_block
        };
        let by_warps = self.max_warps_per_sm / warps_per_block;
        let by_blocks = self.max_blocks_per_sm;
        let by_smem = self.smem_per_sm / smem_alloc;
        // On a tie the register file is named last: cutting registers only
        // helps when it is the sole limit.
        let candidates = [
            (by_warps, Limiter::Warps),
            (by_blocks, Limiter::Blocks),
            (by_smem, Limiter::SharedMemory),
            (by_regs, Limiter::Registers),
        ];
        let (blocks, limiter) = candidates.iter().copied().min_by_key(|c| c.0).unwrap();
        Occupancy {
            warps_per_sm: blocks * warps_per_block,
            blocks_per_sm: Some(blocks),
            limiter,
            regs_per_warp,
        }
    }

    /// Register counts at which the resident warp count changes for this
    /// group shape: `(highest regs per thread that still gets N warps, N)`,
    /// from 1 register up to the per-thread maximum.
    pub fn cliffs(&self, threads: Option<u32>, smem: u32) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = Vec::new();
        for r in 1..=self.max_regs_per_thread {
            let w = self
                .occupancy(Launch {
                    regs: r,
                    threads,
                    smem,
                })
                .warps_per_sm;
            match out.last_mut() {
                Some(last) if last.1 == w => last.0 = r,
                _ => out.push((r, w)),
            }
        }
        out
    }

    /// Fewest registers per thread to drop to reach the next occupancy step
    /// up (`None` when the register file is not the limit).
    pub fn regs_to_next_step(&self, l: Launch) -> Option<(u32, u32)> {
        let now = self.occupancy(l);
        if now.limiter != Limiter::Registers && now.limiter != Limiter::DoesNotFit {
            return None;
        }
        (1..l.regs.min(self.max_regs_per_thread + 1))
            .rev()
            .find_map(|r| {
                let o = self.occupancy(Launch { regs: r, ..l });
                (o.warps_per_sm > now.warps_per_sm).then_some((l.regs - r, o.warps_per_sm))
            })
    }

    /// Registers per thread that can be added before occupancy drops.
    pub fn regs_headroom(&self, l: Launch) -> u32 {
        let now = self.occupancy(l).warps_per_sm;
        let mut r = l.regs;
        while r < self.max_regs_per_thread
            && self.occupancy(Launch { regs: r + 1, ..l }).warps_per_sm == now
        {
            r += 1;
        }
        r - l.regs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn occ(regs: u32, threads: Option<u32>, smem: u32) -> Occupancy {
        SM_120.occupancy(Launch {
            regs,
            threads,
            smem,
        })
    }

    #[test]
    fn warp_granular_register_cliffs_match_the_calculator() {
        // 4 sub-partitions x floor(16384 / round_up(regs*32, 256)), capped at 48.
        let expect = [
            (32, 48),
            (40, 48),
            (48, 40),
            (56, 36),
            (64, 32),
            (72, 28),
            (80, 24),
            (96, 20),
            (128, 16),
            (168, 12),
            (255, 8),
        ];
        for (regs, warps) in expect {
            assert_eq!(occ(regs, None, 0).warps_per_sm, warps, "{regs} regs");
        }
        assert_eq!(occ(41, None, 0).warps_per_sm, 40);
        assert_eq!(occ(129, None, 0).warps_per_sm, 12);
        assert_eq!(occ(169, None, 0).warps_per_sm, 8);
    }

    #[test]
    fn cliff_table_is_the_step_function() {
        let c = SM_120.cliffs(None, 0);
        assert_eq!(
            c,
            vec![
                (40, 48),
                (48, 40),
                (56, 36),
                (64, 32),
                (72, 28),
                (80, 24),
                (96, 20),
                (128, 16),
                (168, 12),
                (255, 8)
            ]
        );
    }

    #[test]
    fn rounding_is_per_warp_in_256_register_units() {
        assert_eq!(SM_120.regs_per_warp(1), 256);
        assert_eq!(SM_120.regs_per_warp(8), 256);
        assert_eq!(SM_120.regs_per_warp(9), 512);
        assert_eq!(SM_120.regs_per_warp(150), 4864);
        assert_eq!(SM_120.regs_per_warp(255), 8192);
    }

    #[test]
    fn home_2847_proxy_examples() {
        // HOME-2847 quoted 150 -> 114 regs as 12 -> 16 warps and 113 -> 86 as 16 -> 20.
        assert_eq!(occ(150, None, 0).warps_per_sm, 12);
        assert_eq!(occ(114, None, 0).warps_per_sm, 16);
        assert_eq!(occ(113, None, 0).warps_per_sm, 16);
        assert_eq!(occ(86, None, 0).warps_per_sm, 20);
    }

    #[test]
    fn compute_blocks() {
        // 256 threads at 32 regs: warp slots bind (6 blocks x 8 warps).
        let o = occ(32, Some(256), 0);
        assert_eq!(
            (o.warps_per_sm, o.blocks_per_sm, o.limiter),
            (48, Some(6), Limiter::Warps)
        );
        // 64 threads at 150 regs: 12 register warps / 2 = 6 blocks.
        let o = occ(150, Some(64), 0);
        assert_eq!(
            (o.warps_per_sm, o.blocks_per_sm, o.limiter),
            (12, Some(6), Limiter::Registers)
        );
        // 1024 threads at 64 regs fills the block register limit exactly: one block.
        let o = occ(64, Some(1024), 0);
        assert_eq!((o.warps_per_sm, o.blocks_per_sm), (32, Some(1)));
        // 1024 threads at 65 regs no longer fits at all.
        assert_eq!(occ(65, Some(1024), 0).limiter, Limiter::DoesNotFit);
        // 32-thread groups: the 24-block cap binds before 48 warps.
        let o = occ(16, Some(32), 0);
        assert_eq!((o.warps_per_sm, o.limiter), (24, Limiter::Blocks));
        // A 96-thread group at 168 regs: 12 register warps hold 4 blocks of 3.
        assert_eq!(occ(168, Some(96), 0).warps_per_sm, 12);
    }

    #[test]
    fn block_register_check_rounds_warps_to_sub_partitions() {
        // 3 warps at 255 regs: 8192 x round_up(3, 4) = 32768 <= 65536, fits;
        // 9 warps at 255: 8192 x 12 = 98304 > 65536, does not.
        assert_ne!(occ(255, Some(96), 0).limiter, Limiter::DoesNotFit);
        assert_eq!(occ(255, Some(288), 0).limiter, Limiter::DoesNotFit);
        // 7 warps at 255 regs: 8192 x 8 = 65536 fits the block check, but the
        // register file holds only 8 such warps: one block.
        assert_eq!(occ(255, Some(224), 0).blocks_per_sm, Some(1));
    }

    #[test]
    fn shared_memory_limits_blocks() {
        // 32 KB + 1 KB reserved = 33 KB per block -> 3 blocks in 100 KB.
        let o = occ(32, Some(128), 32 * 1024);
        assert_eq!(
            (o.blocks_per_sm, o.limiter),
            (Some(3), Limiter::SharedMemory)
        );
        assert_eq!(o.warps_per_sm, 12);
        // 16 KB + 1 KB = 17 KB per block -> 5 blocks, under the 6 the warp slots allow.
        let o = occ(32, Some(256), 16 * 1024);
        assert_eq!(o.blocks_per_sm, Some(5));
    }

    #[test]
    fn steps_and_headroom() {
        let l = Launch {
            regs: 150,
            threads: None,
            smem: 0,
        };
        assert_eq!(SM_120.regs_to_next_step(l), Some((22, 16)));
        assert_eq!(SM_120.regs_headroom(l), 18);
        let l = Launch {
            regs: 96,
            threads: None,
            smem: 0,
        };
        assert_eq!(SM_120.regs_to_next_step(l), Some((16, 24)));
        assert_eq!(SM_120.regs_headroom(l), 0);
        assert_eq!(
            SM_120.regs_to_next_step(Launch {
                regs: 32,
                threads: None,
                smem: 0
            }),
            None
        );
    }

    #[test]
    fn ties_do_not_blame_registers() {
        // 64-thread groups at 40 regs: registers, warps and blocks all allow 24.
        assert_eq!(occ(40, Some(64), 0).limiter, Limiter::Warps);
        // 32-thread groups: the 24-block cap holds wave32 groups to half the SM.
        let o = occ(64, Some(32), 0);
        assert_eq!((o.warps_per_sm, o.limiter), (24, Limiter::Blocks));
    }

    #[test]
    fn over_the_thread_limit_does_not_fit() {
        assert_eq!(occ(256, None, 0).limiter, Limiter::DoesNotFit);
        assert_eq!(occ(256, None, 0).warps_per_sm, 0);
    }
}
