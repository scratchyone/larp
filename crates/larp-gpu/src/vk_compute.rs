//! `LARP_OPT_VK_COMPUTE=1`: the Vulkan compute bridge (`larp-vk-bridge`).
//!
//! Opened once with the host device: a Vulkan device on the same adapter, a
//! shared fence imported as a timeline semaphore. Every compute pipeline the
//! title creates offers its container; the bridge translates it with
//! `larp-spirv` and makes its Vulkan pipeline on its own thread. Each
//! dispatch asks the bridge where it runs and counts the answer.
//!
//! Every dispatch still runs on D3D12. Title memory is not in shared heaps
//! bound into the bridge's window yet (the RFC's V#-in-slot records and
//! window population), so no dispatch can say which window ranges it
//! reaches, and the bridge answers "D3D12" with a reason for each. Off (the
//! default), nothing here runs: no bridge, no translation, one `bool` read
//! per compute pipeline and per dispatch.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_vk_bridge::ProgramId;
use larp_vk_bridge::d3d12::Live;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

static LIVE: OnceLock<Option<Live>> = OnceLock::new();

/// Opens the bridge on the host device (once). A failure is logged and
/// leaves the bridge closed: everything stays on D3D12.
pub(crate) fn open(device: &ID3D12Device, host_wave: u32) {
    LIVE.get_or_init(|| {
        let policy = larp_vk_bridge::Policy::from_env();
        match Live::open(device, policy, host_wave, None) {
            Ok(live) => {
                tracing::info!(
                    device = %live.vk.caps().name,
                    subgroup32 = live.vk.caps().subgroup32,
                    sparse = live.vk.caps().sparse_buffer,
                    host_wave,
                    "vk-bridge: open (shared fence imported); dispatches stay on D3D12 until title memory is in the window"
                );
                Some(live)
            }
            Err(why) => {
                tracing::warn!(%why, "vk-bridge: not opened; every dispatch stays on D3D12");
                None
            }
        }
    });
}

fn live() -> Option<&'static Live> {
    LIVE.get()?.as_ref()
}

/// Offers a compute container to the bridge: its id, when the bridge is open.
pub(crate) fn offer(container: &[u8]) -> Option<ProgramId> {
    if !larp_vk_bridge::enabled() {
        return None;
    }
    Some(live()?.bridge.prepare(container))
}

/// Asks the bridge where a dispatch of `id` runs, and counts the answer.
pub(crate) fn route(id: ProgramId) {
    let Some(live) = live() else { return };
    // No dispatch knows the title ranges it reaches yet (see the module docs).
    let _ = live.bridge.route(id, None);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed).is_multiple_of(1 << 16) {
        let c = live.bridge.counters();
        let (made, refused) = c.programs();
        tracing::info!(
            pipelines = made,
            refused,
            vulkan = c.vulkan(),
            fallbacks = ?c.fallbacks(),
            "vk-bridge: routing"
        );
    }
}
