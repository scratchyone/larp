//! The cache on the card: its three passes' pipelines (DXIL compiled and
//! validated by dxc when this crate is built, `build.rs`) and its buffers.
//!
//! One root signature serves the three passes: nine root constants (b0),
//! then root descriptors: the half parameters (u0), the optimizer's state
//! (u1), the partial network gradients (u2), the grid's gradient sums (u3),
//! the samples or queries (t0) and the answers (u5).

use super::layout::*;
use super::model::Cache;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// The passes' DXIL, empty when the build found no dxc (`build.rs` warns).
pub mod dxil {
    pub const TRAIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nrc/nrc_train.dxil"));
    pub const OPTIMIZE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nrc/nrc_optimize.dxil"));
    pub const QUERY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nrc/nrc_query.dxil"));
    /// The three, by name.
    pub const ALL: [(&str, &[u8]); 3] =
        [("train", TRAIN), ("optimize", OPTIMIZE), ("query", QUERY)];
}

/// Root parameters, in order.
const CONSTANTS: u32 = 0;
const HALF: u32 = 1;
const STATE: u32 = 2;
const PARTIAL: u32 = 3;
const GRID_GRAD: u32 = 4;
const INPUT: u32 = 5;
const ANSWERS: u32 = 6;
/// Root constants (`NrcConstants` in `nrc_common.hlsli`).
const CONSTANT_DWORDS: u32 = 9;

/// The passes' root signature and pipelines.
pub struct Pipelines {
    root: ID3D12RootSignature,
    train: ID3D12PipelineState,
    optimize: ID3D12PipelineState,
    query: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and pipeline states are free-threaded.
unsafe impl Send for Pipelines {}
// SAFETY: as above.
unsafe impl Sync for Pipelines {}

impl Pipelines {
    /// Makes the root signature and the three pipelines on `device`.
    pub fn new(device: &ID3D12Device) -> Result<Pipelines, String> {
        if dxil::ALL.iter().any(|(_, code)| code.is_empty()) {
            return Err("its shaders were not compiled (no dxc when larp-gpu was built)".into());
        }
        let root = crate::host::root_signature_from_params(
            device,
            &[
                crate::host::root_param_constants(0, CONSTANT_DWORDS),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 3),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 5),
            ],
        )
        .map_err(|e| format!("its root signature ({e})"))?;
        let make = |name: &str, code: &[u8]| -> Result<ID3D12PipelineState, String> {
            // SAFETY: the description points at the live code and root signature through the call.
            let pso: ID3D12PipelineState = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            }
            .map_err(|e| format!("its {name} pipeline ({e})"))?;
            crate::host::name(&pso, || format!("larp nrc {name} cs"));
            Ok(pso)
        };
        Ok(Pipelines {
            train: make("train", dxil::TRAIN)?,
            optimize: make("optimize", dxil::OPTIMIZE)?,
            query: make("query", dxil::QUERY)?,
            root,
        })
    }
}

/// A buffer of `bytes` on the card (unordered access) or in the upload heap.
fn buffer(device: &ID3D12Device, bytes: usize, upload: bool) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: if upload {
            D3D12_HEAP_TYPE_UPLOAD
        } else {
            D3D12_HEAP_TYPE_DEFAULT
        },
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if upload {
            D3D12_RESOURCE_FLAG_NONE
        } else {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        },
        ..Default::default()
    };
    let state = if upload {
        D3D12_RESOURCE_STATE_GENERIC_READ
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation from live descriptions. A committed buffer on
    // the card starts zeroed, which the gradients and moments rely on.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
    }
    .map_err(|e| format!("a buffer of {bytes} bytes ({e})"))?;
    made.ok_or_else(|| format!("a buffer of {bytes} bytes (none returned)"))
}

/// Writes `bytes` into upload buffer `to` from its start.
fn fill(to: &ID3D12Resource, bytes: &[u8]) -> Result<(), String> {
    let mut data = std::ptr::null_mut();
    // SAFETY: a live upload buffer of at least `bytes.len()` bytes, mapped whole and written once.
    unsafe {
        to.Map(0, None, Some(&mut data))
            .map_err(|e| format!("mapping an upload buffer ({e})"))?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
        to.Unmap(0, None);
    }
    Ok(())
}

/// A transition of a whole buffer.
fn transition(
    resource: &ID3D12Resource,
    from: D3D12_RESOURCE_STATES,
    to: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: borrowed for the duration of `ResourceBarrier`.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

/// Every unordered-access write before it is seen by what follows.
fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    }
}

/// One cache: its pipelines, its buffers and its optimizer's step.
pub struct Context {
    pipelines: &'static Pipelines,
    half: ID3D12Resource,
    state: ID3D12Resource,
    partial: ID3D12Resource,
    grid_grad: ID3D12Resource,
    /// The first weights in upload buffers, kept with the cache so they
    /// outlive the copy the first recording makes. (A cache is dropped only
    /// once the card has finished every list it was recorded into.)
    first: [ID3D12Resource; 2],
    /// Whether a recording has copied them over.
    copied: bool,
    pub adam: Adam,
    step: u32,
}

impl Context {
    /// A cache on `device` starting from [`Cache::new`]`(seed)`'s weights.
    pub fn new(
        device: &ID3D12Device,
        pipelines: &'static Pipelines,
        seed: u64,
    ) -> Result<Context, String> {
        let start = Cache::new(seed);
        let half: Vec<u8> = start
            .half
            .iter()
            .flat_map(|&w| super::model::f32_to_half(w).to_le_bytes())
            .collect();
        let mut state = vec![0u8; STATE_BYTES];
        for (i, w) in start.master.iter().enumerate() {
            state[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let half_up = buffer(device, HALF_BYTES, true)?;
        let state_up = buffer(device, STATE_BYTES, true)?;
        fill(&half_up, &half)?;
        fill(&state_up, &state)?;
        Ok(Context {
            pipelines,
            half: buffer(device, HALF_BYTES, false)?,
            state: buffer(device, STATE_BYTES, false)?,
            partial: buffer(device, PARTIAL_BYTES, false)?,
            grid_grad: buffer(device, GRID_GRAD_BYTES, false)?,
            first: [half_up, state_up],
            copied: false,
            adam: Adam::default(),
            step: 0,
        })
    }

    /// Binds the root signature, `pso`, `constants` and the cache's buffers.
    ///
    /// # Safety
    /// `list` is open.
    unsafe fn bind(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        pso: &ID3D12PipelineState,
        constants: &[u32; 9],
    ) {
        // SAFETY: an open list; live buffers; the first weights' copies
        // reach the card before any pass reads them.
        unsafe {
            if !self.copied {
                self.copied = true;
                list.CopyBufferRegion(&self.half, 0, &self.first[0], 0, HALF_BYTES as u64);
                list.CopyBufferRegion(&self.state, 0, &self.first[1], 0, STATE_BYTES as u64);
                list.ResourceBarrier(&[
                    transition(
                        &self.half,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                    transition(
                        &self.state,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                ]);
            }
            list.SetComputeRootSignature(&self.pipelines.root);
            list.SetPipelineState(pso);
            list.SetComputeRoot32BitConstants(
                CONSTANTS,
                CONSTANT_DWORDS,
                constants.as_ptr().cast(),
                0,
            );
            list.SetComputeRootUnorderedAccessView(HALF, self.half.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(STATE, self.state.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(PARTIAL, self.partial.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(
                GRID_GRAD,
                self.grid_grad.GetGPUVirtualAddress(),
            );
        }
    }

    /// Records one optimizer step: the training pass on the `count` samples
    /// at `samples` (at most [`BATCH`], [`SAMPLE_BYTES`] each), then Adam.
    /// The caller restores its own root signature, pipeline and bindings.
    ///
    /// # Safety
    /// `list` is open; `samples` is a live buffer's address holding `count`
    /// samples, readable by a compute shader.
    pub unsafe fn record_step(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        samples: u64,
        count: u32,
    ) {
        let count = count.min(BATCH as u32);
        if count == 0 {
            return;
        }
        let groups = count.div_ceil(TRAIN_GROUP as u32);
        self.step += 1;
        let t = self.step as i32;
        let a = self.adam;
        let constants = [
            count,
            groups,
            a.lr_mlp.to_bits(),
            a.lr_grid.to_bits(),
            a.beta1.to_bits(),
            a.beta2.to_bits(),
            (1.0 / (1.0 - a.beta1.powi(t))).to_bits(),
            (1.0 / (1.0 - a.beta2.powi(t))).to_bits(),
            a.epsilon.to_bits(),
        ];
        let pipelines = self.pipelines;
        // SAFETY: as the caller promises; the barriers order the passes.
        unsafe {
            self.bind(list, &pipelines.train, &constants);
            list.SetComputeRootShaderResourceView(INPUT, samples);
            list.Dispatch(groups, 1, 1);
            list.ResourceBarrier(&[uav_barrier()]);
            self.bind(list, &pipelines.optimize, &constants);
            list.Dispatch((PARAMS as u32 / 2).div_ceil(OPTIMIZE_GROUP as u32), 1, 1);
            list.ResourceBarrier(&[uav_barrier()]);
        }
    }

    /// Records the query pass: radiance for the `count` queries at `queries`
    /// ([`QUERY_BYTES`] each) into `answers` ([`ANSWER_BYTES`] each).
    ///
    /// # Safety
    /// `list` is open; `queries` and `answers` are live buffers' addresses
    /// of at least `count` entries, `answers` in unordered access.
    pub unsafe fn record_query(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        queries: u64,
        answers: u64,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let mut constants = [0u32; 9];
        constants[0] = count;
        let pipelines = self.pipelines;
        // SAFETY: as the caller promises.
        unsafe {
            self.bind(list, &pipelines.query, &constants);
            list.SetComputeRootShaderResourceView(INPUT, queries);
            list.SetComputeRootUnorderedAccessView(ANSWERS, answers);
            list.Dispatch(count.div_ceil(QUERY_GROUP as u32), 1, 1);
        }
    }
}

/// The pipelines, made once on the first call (the switch is on); `None`
/// with a warning when they cannot be.
pub(crate) fn pipelines(device: &ID3D12Device, native_16bit: bool) -> Option<&'static Pipelines> {
    static MADE: std::sync::OnceLock<Option<Pipelines>> = std::sync::OnceLock::new();
    MADE.get_or_init(|| {
        if !native_16bit {
            tracing::warn!("neural radiance cache (LARP_OPT_NRC): the card has no native 16-bit shader ops; off");
            return None;
        }
        let started = std::time::Instant::now();
        match Pipelines::new(device) {
            Ok(p) => {
                tracing::info!(
                    ms = started.elapsed().as_millis() as u64,
                    "neural radiance cache (LARP_OPT_NRC): train, optimize and query pipelines made; no title pass is changed yet"
                );
                Some(p)
            }
            Err(e) => {
                tracing::warn!("neural radiance cache (LARP_OPT_NRC): {e}; off");
                None
            }
        }
    })
    .as_ref()
}
