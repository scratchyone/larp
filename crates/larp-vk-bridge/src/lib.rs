//! An opt-in bridge that runs console wave32 compute programs on Vulkan, in
//! the same frame as the D3D12 work around them (Vulkan Stage 3 prototype,
//! `docs/vulkan-unified-memory-rfc.md`; the RFC's "interop offload" stage).
//!
//! - **Memory.** Title memory the GPU owns lives in D3D12 heaps created
//!   shared (`ID3D12Device::CreateSharedHandle`). Each is imported into
//!   Vulkan (`VK_KHR_external_memory_win32`, `D3D12_HEAP_BIT`) and bound by
//!   `vkQueueBindSparse` into one sparse buffer with a device address at the
//!   heap's title address: the flat window of [`window`]. A program reaches
//!   title address `va` at device address `va + va_base` (`larp-spirv`'s push
//!   constant), one 64-bit add.
//! - **Ordering.** One `ID3D12Fence` created shared is imported as a Vulkan
//!   timeline semaphore (`VK_KHR_external_semaphore_win32`,
//!   `D3D12_FENCE_BIT`): D3D12 signals `n`, Vulkan waits `n` and signals
//!   `n + 1`, D3D12 waits `n + 1` ([`timeline`]). The CPU waits for nothing.
//! - **Programs.** A container's compute program is translated by
//!   `larp-spirv`, checked against the device and the policy ([`qualify`]),
//!   and made into a compute pipeline (`vkCreateComputePipelines`, through
//!   one `VkPipelineCache`) on a worker thread, once per container.
//! - **Fallback.** Every dispatch the bridge cannot run says why
//!   ([`Fallback`]) and runs on D3D12 as it always has. Off (the default),
//!   there is no bridge object at all.
//!
//! The bridge never sets `larp-shader`'s process-wide host wave (the DXIL
//! path's input): it refuses every program unless the host already runs
//! waves of 32.

pub mod handle;
pub mod heaps;
pub mod layout;
pub mod qualify;
pub mod timeline;
pub mod vk;
pub mod vsharp;
pub mod window;

#[cfg(windows)]
pub mod d3d12;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use larp_spirv::Spirv;

pub use heaps::{Piece, TitleHeaps};
pub use layout::{RootArg, user_sgprs};
pub use qualify::{DeviceCaps, Fallback, Policy, Requirements};
pub use vsharp::BufferDesc;
pub use window::{Range, VaWindow};

/// `LARP_OPT_VK_COMPUTE=1`: open the bridge. Read once.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_OPT_VK_COMPUTE");
        tracing::info!(
            on,
            "perf: Vulkan compute bridge (LARP_OPT_VK_COMPUTE, opt-in)"
        );
        on
    })
}

/// A container's identity: the BLAKE3 of its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProgramId(pub [u8; 32]);

impl ProgramId {
    pub fn of(container: &[u8]) -> Self {
        Self(*blake3::hash(container).as_bytes())
    }
}

impl fmt::Display for ProgramId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in &self.0[..8] {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

/// What makes pipelines: the Vulkan device, or a stand-in in tests.
pub trait Backend: Send + Sync + 'static {
    type Pipeline: Send + Sync + 'static;
    fn caps(&self) -> &DeviceCaps;
    fn make_pipeline(&self, spirv: &Spirv, req: &Requirements) -> Result<Self::Pipeline, String>;
}

impl Backend for vk::Vk {
    type Pipeline = vk::Pipeline;

    fn caps(&self) -> &DeviceCaps {
        vk::Vk::caps(self)
    }

    fn make_pipeline(&self, spirv: &Spirv, req: &Requirements) -> Result<Self::Pipeline, String> {
        vk::Vk::make_pipeline(self, &spirv.words, req).map_err(|e| e.to_string())
    }
}

/// A program ready to run on Vulkan.
#[derive(Debug)]
pub struct Program<P> {
    pub id: ProgramId,
    pub pipeline: P,
    pub req: Requirements,
    /// User SGPRs the dispatch pushes.
    pub user_sgprs: u8,
    /// Where the root parameters arrive in them ([`layout::user_sgprs`]);
    /// empty for a program made from SPIR-V alone.
    pub layout: Vec<larp_shader::RootParam>,
    pub stats: larp_spirv::Stats,
}

enum Entry<P> {
    Preparing,
    Ready(Arc<Program<P>>),
    Refused(Fallback),
}

/// Where a dispatch runs.
#[derive(Debug)]
pub enum Route<P> {
    Vulkan(Arc<Program<P>>),
    D3d12(Fallback),
}

impl<P> Route<P> {
    pub fn fallback(&self) -> Option<&Fallback> {
        match self {
            Self::Vulkan(_) => None,
            Self::D3d12(f) => Some(f),
        }
    }
}

/// Counts of routing decisions, by fallback name ("vulkan" for runs).
#[derive(Default)]
pub struct Counters {
    by: Mutex<HashMap<&'static str, u64>>,
    vulkan: AtomicU64,
    translated: AtomicU64,
    refused: AtomicU64,
}

impl Counters {
    fn route(&self, f: Option<&Fallback>) {
        match f {
            None => {
                self.vulkan.fetch_add(1, Ordering::Relaxed);
            }
            Some(f) => {
                *self
                    .by
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry(f.name())
                    .or_default() += 1
            }
        }
    }

    /// Dispatches routed to Vulkan.
    pub fn vulkan(&self) -> u64 {
        self.vulkan.load(Ordering::Relaxed)
    }

    /// Dispatches that stayed on D3D12, by reason.
    pub fn fallbacks(&self) -> Vec<(&'static str, u64)> {
        let mut v: Vec<_> = self
            .by
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(k, n)| (*k, *n))
            .collect();
        v.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }

    /// Programs made into pipelines, and programs refused.
    pub fn programs(&self) -> (u64, u64) {
        (
            self.translated.load(Ordering::Relaxed),
            self.refused.load(Ordering::Relaxed),
        )
    }
}

struct Inner<B: Backend> {
    backend: Arc<B>,
    policy: Policy,
    host_wave: u32,
    programs: RwLock<HashMap<ProgramId, Entry<B::Pipeline>>>,
    /// Title ranges with memory bound in the window (bookkeeping only: the
    /// window's owner keeps it in step with the sparse binds).
    window: RwLock<Option<VaWindow>>,
    counters: Counters,
}

impl<B: Backend> Inner<B> {
    fn make(&self, id: ProgramId, container: &[u8]) -> Entry<B::Pipeline> {
        if self.host_wave != 32 {
            return Entry::Refused(Fallback::HostWaveNot32(self.host_wave));
        }
        if let Err(f) = self.backend.caps().baseline() {
            return Entry::Refused(f);
        }
        let options = self.backend.caps().float_controls;
        let translated = std::panic::catch_unwind(|| translate(container, &options));
        let (layout, spirv) = match translated {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => return Entry::Refused(Fallback::Untranslated(e.to_string())),
            Err(_) => {
                return Entry::Refused(Fallback::Untranslated("the translator panicked".into()));
            }
        };
        self.make_spirv(id, &spirv, layout)
    }

    fn make_spirv(
        &self,
        id: ProgramId,
        spirv: &Spirv,
        layout: Vec<larp_shader::RootParam>,
    ) -> Entry<B::Pipeline> {
        let req = match qualify::qualify(spirv, self.backend.caps(), self.policy) {
            Ok(r) => r,
            Err(f) => return Entry::Refused(f),
        };
        match self.backend.make_pipeline(spirv, &req) {
            Ok(pipeline) => Entry::Ready(Arc::new(Program {
                id,
                pipeline,
                req,
                user_sgprs: spirv.user_sgprs,
                layout,
                stats: spirv.stats.clone(),
            })),
            Err(e) => Entry::Refused(Fallback::PipelineFailed(e)),
        }
    }

    fn settle(&self, id: ProgramId, e: Entry<B::Pipeline>) {
        match &e {
            Entry::Ready(_) => {
                self.counters.translated.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(%id, "vk-bridge: pipeline made");
            }
            Entry::Refused(f) => {
                self.counters.refused.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(%id, why = %f, "vk-bridge: stays on D3D12");
            }
            Entry::Preparing => {}
        }
        self.programs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, e);
    }
}

/// The routing half of the bridge: which programs have Vulkan pipelines and
/// whether a dispatch's memory is in the window.
pub struct Bridge<B: Backend> {
    inner: Arc<Inner<B>>,
    jobs: Option<Mutex<mpsc::Sender<(ProgramId, Vec<u8>)>>>,
}

impl<B: Backend> Bridge<B> {
    /// A bridge over `backend`. `host_wave` is the host's widest wave (the
    /// value the process gave `larp_shader::emit::set_host_max_wave`).
    /// `background`: make pipelines on a worker thread, else in [`Bridge::prepare`].
    pub fn new(backend: Arc<B>, policy: Policy, host_wave: u32, background: bool) -> Self {
        let inner = Arc::new(Inner {
            backend,
            policy,
            host_wave,
            programs: RwLock::new(HashMap::new()),
            window: RwLock::new(None),
            counters: Counters::default(),
        });
        let jobs = background.then(|| {
            let (tx, rx) = mpsc::channel::<(ProgramId, Vec<u8>)>();
            let worker = Arc::clone(&inner);
            let spawned = std::thread::Builder::new()
                .name("larp-vk-bridge".into())
                .spawn(move || {
                    for (id, container) in rx {
                        let e = worker.make(id, &container);
                        worker.settle(id, e);
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!("vk-bridge: no worker thread ({e}); pipelines are made in place");
            }
            Mutex::new(tx)
        });
        Self { inner, jobs }
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.inner.backend
    }

    pub fn counters(&self) -> &Counters {
        &self.inner.counters
    }

    /// Offers a container: its pipeline is made once (on the worker when
    /// there is one). Cheap for a container seen before.
    pub fn prepare(&self, container: &[u8]) -> ProgramId {
        let id = ProgramId::of(container);
        {
            let mut programs = self
                .inner
                .programs
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if programs.contains_key(&id) {
                return id;
            }
            programs.insert(id, Entry::Preparing);
        }
        let queued = self.jobs.as_ref().is_some_and(|tx| {
            tx.lock()
                .unwrap_or_else(|e| e.into_inner())
                .send((id, container.to_vec()))
                .is_ok()
        });
        if !queued {
            let e = self.inner.make(id, container);
            self.inner.settle(id, e);
        }
        id
    }

    /// Makes an already translated program's pipeline (tests, tools).
    pub fn prepare_spirv(&self, id: ProgramId, spirv: &Spirv) -> Route<B::Pipeline> {
        let e = self.inner.make_spirv(id, spirv, Vec::new());
        let route = match &e {
            Entry::Ready(p) => Route::Vulkan(Arc::clone(p)),
            Entry::Refused(f) => Route::D3d12(f.clone()),
            Entry::Preparing => Route::D3d12(Fallback::Preparing),
        };
        self.inner.settle(id, e);
        route
    }

    /// Where a dispatch of program `id` runs. `footprint`: the title ranges
    /// it reaches, when the caller knows them; without them it cannot run
    /// on Vulkan (an address outside the window would be a device fault).
    pub fn route(&self, id: ProgramId, footprint: Option<&[Range]>) -> Route<B::Pipeline> {
        let route = self.decide(id, footprint);
        self.inner.counters.route(route.fallback());
        route
    }

    /// The made program `id`, or why there is none, without counting a
    /// routing decision (the caller plans the dispatch with it, then routes).
    pub fn ready(&self, id: ProgramId) -> Result<Arc<Program<B::Pipeline>>, Fallback> {
        match self
            .inner
            .programs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
        {
            None | Some(Entry::Preparing) => Err(Fallback::Preparing),
            Some(Entry::Refused(f)) => Err(f.clone()),
            Some(Entry::Ready(p)) => Ok(Arc::clone(p)),
        }
    }

    /// Counts a dispatch the caller kept on D3D12 for `f` before routing it.
    pub fn stayed(&self, f: &Fallback) {
        self.inner.counters.route(Some(f));
    }

    fn decide(&self, id: ProgramId, footprint: Option<&[Range]>) -> Route<B::Pipeline> {
        let program = match self
            .inner
            .programs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
        {
            None | Some(Entry::Preparing) => return Route::D3d12(Fallback::Preparing),
            Some(Entry::Refused(f)) => return Route::D3d12(f.clone()),
            Some(Entry::Ready(p)) => Arc::clone(p),
        };
        let Some(footprint) = footprint else {
            return Route::D3d12(Fallback::UnknownFootprint);
        };
        let window = self.inner.window.read().unwrap_or_else(|e| e.into_inner());
        match window.as_ref() {
            Some(w) if footprint.iter().all(|r| w.covers(*r)) => Route::Vulkan(program),
            _ => Route::D3d12(Fallback::NotInWindow),
        }
    }

    /// Replaces the window's bookkeeping (the owner of the sparse buffer
    /// calls this after every bind or unbind).
    pub fn set_window(&self, w: Option<VaWindow>) {
        *self.inner.window.write().unwrap_or_else(|e| e.into_inner()) = w;
    }

    /// `va_base` for the dispatches, while there is a window.
    pub fn va_base(&self) -> Option<u64> {
        self.inner
            .window
            .read()
            .ok()?
            .as_ref()
            .map(VaWindow::va_base)
    }

    /// Waits (tests, tools) until no program is being made, up to `ms`.
    pub fn settle(&self, ms: u64) -> bool {
        let start = std::time::Instant::now();
        loop {
            let busy = self
                .inner
                .programs
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .any(|e| matches!(e, Entry::Preparing));
            if !busy {
                return true;
            }
            if start.elapsed().as_millis() as u64 > ms {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Takes every made program out (for teardown: the owner destroys the
    /// pipelines once nothing in flight uses them).
    pub fn drain(&self) -> Vec<Arc<Program<B::Pipeline>>> {
        self.inner
            .programs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .filter_map(|(_, e)| match e {
                Entry::Ready(p) => Some(p),
                _ => None,
            })
            .collect()
    }
}

/// `larp_spirv::compute` with the device's float controls, and the
/// program's root layout.
fn translate(
    container: &[u8],
    options: &larp_spirv::Options,
) -> Result<(Vec<larp_shader::RootParam>, Spirv), larp_shader::ShaderError> {
    use larp_shader::ShaderError;
    use larp_shader::native::HwStage;
    let c = larp_shader::Container::parse(container)?;
    let dxil = c
        .part(larp_shader::FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let native = larp_shader::native_programs(dxil.data)?
        .into_iter()
        .find(|p| p.stage == HwStage::Cs)
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a compute program",
        })?;
    Ok((
        native.layout.clone(),
        larp_spirv::compute_program_with(&native, options)?,
    ))
}

/// The push constants of a dispatch of `p` under `va_base`.
pub fn push_for<P>(
    p: &Program<P>,
    va_base: u64,
    heaps: [u64; 2],
    code: u64,
    user: &[u32],
) -> vk::PushConstants {
    let n = usize::from(p.user_sgprs);
    let mut user = user[..n.min(user.len())].to_vec();
    user.resize(n, 0);
    vk::PushConstants {
        va_base,
        view_heap: heaps[0],
        sampler_heap: heaps[1],
        code,
        user,
    }
}
