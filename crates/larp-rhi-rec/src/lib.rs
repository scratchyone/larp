//! P3 of the Vulkan backend: `larp-gpu`'s draw, dispatch, mesh and
//! `ExecuteIndirect` recording on the larp-rhi boundary, with D3D12's list
//! semantics kept ([`Recorder`]) and root arguments laid out as push data
//! ([`PushLayout`]). Platform independent: tested on lavapipe.

pub mod layout;
pub mod recorder;

pub use layout::{LayoutError, ParamKind, PushLayout};
pub use recorder::{Action, Depth, Identity, Point, RecordArg, Recorder, Resolve, Stats, Target, Unsupported};

/// The op-recording mock device (for tests here and in `larp-gpu`).
#[cfg(any(test, feature = "mock"))]
pub mod mock;
#[cfg(test)]
mod tests;

// SAFETY: the raw texture pointers name textures `Recorder::set_targets`'
// caller keeps alive; textures are `Send + Sync`.
unsafe impl<D: larp_rhi::Device> Send for Recorder<D> {}
