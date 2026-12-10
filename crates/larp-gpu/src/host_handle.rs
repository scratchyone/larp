//! Host objects of either backend (handoffs/vulkan/V4-backend.md §6).
//!
//! The backend is chosen once, when the host device is made (`LARP_BACKEND`,
//! honoured only in a build with the `vulkan` feature), and every host
//! object is made on that backend only: never both, no twins.
//!
//! Without the `vulkan` feature each handle IS the D3D12 COM type (a type
//! alias): no call site, layout or code changes in the shipping build. With
//! it, each is an enum of a D3D12 and a Vulkan (`larp_rhi::vk`) object. Call
//! sites written `.d3d12().Method()` ([`AsD3d12`]) compile in both builds;
//! the Vulkan arm is added where a lane ports the call (through `larp_rhi`).

use windows::Win32::Graphics::Direct3D12::{
    ID3D12DescriptorHeap, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Heap, ID3D12PipelineState,
    ID3D12QueryHeap, ID3D12Resource,
};

/// Which backend the host device was made on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    D3d12,
    #[cfg(feature = "vulkan")]
    Vulkan,
}

impl Backend {
    /// `LARP_BACKEND=vulkan`; D3D12 otherwise.
    #[cfg(feature = "vulkan")]
    pub fn from_env() -> Self {
        if matches!(larp_core::switch::word("LARP_BACKEND", &["vulkan", "vk"]), Some(_)) {
            return Backend::Vulkan;
        }
        Backend::D3d12
    }

    /// Without the `vulkan` feature: D3D12, a constant.
    #[cfg(not(feature = "vulkan"))]
    #[inline(always)]
    pub const fn from_env() -> Self {
        Backend::D3d12
    }
}

/// `.d3d12()` on a handle: the D3D12 object. Written this way, a call site
/// compiles in both builds (the handle is the COM type itself without the
/// `vulkan` feature, an enum with it).
pub trait AsD3d12 {
    type Raw;
    fn d3d12(&self) -> &Self::Raw;
}

#[cfg(feature = "vulkan")]
static BACKEND: std::sync::OnceLock<Backend> = std::sync::OnceLock::new();

/// The backend the host device was made on; set once by whoever makes it
/// ([`set_backend`]), D3D12 until then.
#[cfg(feature = "vulkan")]
pub fn backend() -> Backend {
    *BACKEND.get().unwrap_or(&Backend::D3d12)
}

/// Without the `vulkan` feature: always D3D12, a constant (no code, no
/// static in the shipping build).
#[cfg(not(feature = "vulkan"))]
#[inline(always)]
pub const fn backend() -> Backend {
    Backend::D3d12
}

/// Fixes the backend. Called once, where the host device is made.
#[cfg(feature = "vulkan")]
pub fn set_backend(b: Backend) {
    let _ = BACKEND.set(b);
}

#[cfg(not(feature = "vulkan"))]
#[inline(always)]
pub const fn set_backend(_: Backend) {}

#[cfg(feature = "vulkan")]
static VK_DEVICE: std::sync::OnceLock<std::sync::Arc<larp_rhi::vk::VkDevice>> = std::sync::OnceLock::new();

/// Registers the Vulkan host device; called once by whoever makes it.
#[cfg(feature = "vulkan")]
pub fn set_vk_device(d: std::sync::Arc<larp_rhi::vk::VkDevice>) {
    let _ = VK_DEVICE.set(d);
}

/// The Vulkan host device: `None` on D3D12 (or before it is made).
#[cfg(feature = "vulkan")]
pub fn vk_device() -> Option<&'static std::sync::Arc<larp_rhi::vk::VkDevice>> {
    VK_DEVICE.get()
}

macro_rules! host_object {
    ($(#[$m:meta])* $name:ident, $d3d12:ty, $vk:ty) => {
        // Without the feature: the COM type itself (no call site, layout or
        // code changes in the shipping build).
        #[cfg(not(feature = "vulkan"))]
        $(#[$m])*
        pub type $name = $d3d12;

        #[cfg(not(feature = "vulkan"))]
        impl AsD3d12 for $d3d12 {
            type Raw = $d3d12;
            #[inline(always)]
            fn d3d12(&self) -> &$d3d12 {
                self
            }
        }

        #[cfg(feature = "vulkan")]
        $(#[$m])*
        #[derive(Clone)]
        pub enum $name {
            D3d12($d3d12),
            Vk(std::sync::Arc<$vk>),
        }

        #[cfg(feature = "vulkan")]
        impl AsD3d12 for $name {
            type Raw = $d3d12;
            /// Panics on a Vulkan object: a call site that reaches it with one
            /// has not been ported yet.
            #[inline(always)]
            fn d3d12(&self) -> &$d3d12 {
                match self {
                    $name::D3d12(x) => x,
                    $name::Vk(_) => panic!(concat!(stringify!($name), ": a D3D12 call on a Vulkan object (call site not ported)")),
                }
            }
        }

        #[cfg(feature = "vulkan")]
        impl $name {
            pub fn vk(&self) -> Option<&$vk> {
                match self {
                    $name::Vk(x) => Some(x),
                    _ => None,
                }
            }
        }

        #[cfg(feature = "vulkan")]
        impl From<$d3d12> for $name {
            fn from(x: $d3d12) -> Self {
                $name::D3d12(x)
            }
        }
    };
}

host_object!(
    /// A host buffer (D3D12: a buffer resource; Vulkan: a larp-rhi buffer).
    HostBuffer, ID3D12Resource, larp_rhi::vk::Buffer
);
host_object!(HostHeap, ID3D12Heap, larp_rhi::vk::Heap);
host_object!(HostFence, ID3D12Fence, larp_rhi::vk::Timeline);
host_object!(HostPipeline, ID3D12PipelineState, larp_rhi::vk::Pipeline);
host_object!(HostDescriptors, ID3D12DescriptorHeap, larp_rhi::vk::DescriptorHeap);
host_object!(HostQueries, ID3D12QueryHeap, larp_rhi::vk::QueryPool);

/// A host texture. Without the feature, the same COM type as [`HostBuffer`]
/// (D3D12 has one resource interface), so it shares its `AsD3d12`.
#[cfg(not(feature = "vulkan"))]
pub type HostTexture = ID3D12Resource;

#[cfg(feature = "vulkan")]
#[derive(Clone)]
pub enum HostTexture {
    D3d12(ID3D12Resource),
    Vk(std::sync::Arc<larp_rhi::vk::Texture>),
}

#[cfg(feature = "vulkan")]
impl AsD3d12 for HostTexture {
    type Raw = ID3D12Resource;
    #[inline(always)]
    fn d3d12(&self) -> &ID3D12Resource {
        match self {
            HostTexture::D3d12(x) => x,
            HostTexture::Vk(_) => panic!("HostTexture: a D3D12 call on a Vulkan object (call site not ported)"),
        }
    }
}

/// A host command list. Without the feature, the D3D12 list itself; with
/// it, also a Vulkan list behind a lock (a command buffer records from one
/// thread at a time, and larp-gpu shares lists `&` across recording threads).
#[cfg(not(feature = "vulkan"))]
pub type HostCmd = ID3D12GraphicsCommandList;

#[cfg(not(feature = "vulkan"))]
impl AsD3d12 for ID3D12GraphicsCommandList {
    type Raw = ID3D12GraphicsCommandList;
    #[inline(always)]
    fn d3d12(&self) -> &ID3D12GraphicsCommandList {
        self
    }
}

#[cfg(feature = "vulkan")]
pub enum HostCmd {
    D3d12(ID3D12GraphicsCommandList),
    Vk(std::sync::Mutex<larp_rhi::vk::List>),
}

#[cfg(feature = "vulkan")]
impl AsD3d12 for HostCmd {
    type Raw = ID3D12GraphicsCommandList;
    #[inline(always)]
    fn d3d12(&self) -> &ID3D12GraphicsCommandList {
        match self {
            HostCmd::D3d12(x) => x,
            HostCmd::Vk(_) => panic!("HostCmd: a D3D12 call on a Vulkan list (call site not ported)"),
        }
    }
}
