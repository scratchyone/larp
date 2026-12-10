//! The profiling half of the host boundary (P9 of HOME-3062's Vulkan
//! backend): what `larp-gpu`'s gpuprof (F11), cardzones and vrs record on
//! a host list, over [`larp_rhi::Device`] so one implementation serves
//! host D3D12 and Vulkan.
//!
//! - [`stamps::Capture`]: gpuprof's one heap of timestamps for a capture,
//!   handed to lists in chunks, resolved per list into one mapped read-back
//!   buffer ([`stamps::Slots`] is a list's share).
//! - [`stamps::ListStamps`]: cardzones' per-list heap: marks, the close's
//!   timestamp, and the close that measures its own read-back.
//! - [`clock`]: ticks to time, valid-bit masking, and the per-queue
//!   calibration pairs gpuprof's report aligns the queues with.
//! - [`vrs`]: the title's `RSSetShadingRate` / `RSSetShadingRateImage`
//!   arguments to [`larp_rhi::ShadingRate`] and [`larp_rhi::ShadingCombiner`],
//!   with the same clamps `larp-gpu`'s vrs applies on D3D12.
//!
//! Where Vulkan differs from D3D12 and this crate makes up the difference:
//! queries must be reset before they are written again (a capture resets its
//! whole heap from the CPU before it starts, a list's heap at the list's
//! start), query results may only be copied outside a render pass (both
//! resolves happen at a list's close, after its last pass ends), and only
//! `timestamp_bits` of a value count.

pub mod clock;
pub mod stamps;
pub mod vrs;
