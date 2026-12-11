//! Static samplers given to the host's driver in one order in every run
//! under Wine (`super` fixes them on native Windows NVIDIA: [`super::TITLE`]).
//!
//! Adapted from Darner's static-sampler order (TrustNo1/Darner,
//! GPL-3.0-or-later, `crates/darner-gpu/src/pipeline/samplers.rs`), which
//! makes the list's samplers in root signatures; here each also gets a
//! compute pipeline of its own, which the descriptor-heap path needs (below).
//!
//! Under vkd3d-proton's descriptor-heap path (`VK_EXT_descriptor_heap`, its
//! default on NVIDIA), a root signature's static samplers are only described
//! to the driver (`libs/vkd3d/state.c`,
//! `d3d12_root_signature_init_static_samplers`: `pEmbeddedSampler`). The
//! NVIDIA driver gives each distinct sampler a place in a table of its own
//! when the first pipeline that samples through it is compiled, and a
//! compiled pipeline holds its samplers' places. The driver's caches (its
//! disk cache, and the `VkPipelineCache` in each of our cached blobs) find a
//! pipeline again only where those places are the same.
//!
//! The pipeline workers make the title's pipelines in an order that differs
//! from run to run, so the places did, and a start compiled again what the
//! run before had compiled. Measured with larp v1.1.6 under Proton (RTX 4070
//! SUPER, NVIDIA 620.85.02, 2026-12-06): the start's queue of 83,513 (2,685
//! compute pipelines loaded from their blobs) took 10 min 11 s, 2 min 22 s
//! and 9 min 53 s on three starts in a row with nothing compiled without a
//! blob, the driver's compiler took 34 % of the process's samples during the
//! last one, and its disk cache grew by 9 MB in 20 s of it. With the order
//! fixed: 10 to 12 s and nothing added to the driver's cache, with 2, 12 and
//! 16 workers. A test with Darner on the same card (620.73.04): 60 of the
//! title's pipelines took 714 ms each the first time, 31 ms again in the same
//! order and 468 ms in the reverse order; made after one pipeline per sampler
//! in a fixed order, 17.8 ms in the reverse order (root signatures alone did
//! not fix the places).
//!
//! So every distinct static sampler is written to a list beside the cached
//! blobs ([`FILE`], one line each, in the order first met), and when the host
//! device is made, before anything else has a static sampler, each sampler of
//! the list gets a compute pipeline of its own that samples through it, made
//! in the list's order and kept for the life of the process ([`prime`]). A
//! sampler's place is then its line in the list, whichever pipeline asks for
//! it first. A sampler met later ([`know`]) is added at the end of the list
//! and made at once, before the pipeline that met it; its place is fixed from
//! the next start on.
//!
//! `LARP_SAMPLER_ORDER=0`: in the order the pipelines happen to be made, as
//! before.

use std::collections::HashSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Instant;

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

/// The list, beside the folders of cached blobs.
const FILE: &str = "static-samplers.txt";

/// A sampler as the host is given it (`super::host`'s root signatures):
/// filter, the three address modes, the LOD bias (bits), the anisotropy,
/// the comparison, the border, the least and the greatest LOD (bits).
type Words = [u32; 10];

/// Those made so far in this process, for [`know`]'s quick answer.
static SEEN: RwLock<Option<HashSet<Words>>> = RwLock::new(None);

struct Made {
    known: HashSet<Words>,
    /// Root signatures and pipelines that sample through them: kept, so
    /// that the driver keeps their places.
    kept: Vec<ID3D12RootSignature>,
    pipelines: Vec<ID3D12PipelineState>,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for Made {}

static MADE: Mutex<Option<Made>> = Mutex::new(None);

/// `LARP_SAMPLER_ORDER=0` turns it off.
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_SAMPLER_ORDER").is_none_or(|v| v != "0"))
}

/// Under Wine, unless turned off. On native Windows the places are fixed by
/// the title's list instead (`super::prime`, `super::places`), and blob
/// names hold them there, except for a cache a build before that made
/// native blobs under this list ([`kept_natively`]).
pub(crate) fn on() -> bool {
    wanted() && (crate::host::on_wine() || kept_natively())
}

/// Whether the cache folder holds a list written on native Windows by a
/// build that fixed the places by it there (fd809ca): its blobs, in the
/// `-so1` folders (`super::super::blobs::native_windows_dir`), hold the
/// list's places and are named without them, so they stay valid only with
/// the samplers made in the list's order.
fn kept_natively() -> bool {
    static KEPT: OnceLock<bool> = OnceLock::new();
    if let Some(kept) = KEPT.get() {
        return *kept;
    }
    let Some(dir) = super::super::blobs::dir() else {
        return false;
    };
    *KEPT.get_or_init(|| {
        let kept = listed_at(dir);
        if kept && !crate::host::on_wine() {
            tracing::info!(
                list = %dir.join(FILE).display(),
                "static samplers: this cache's list fixes their places on native Windows too, its -so1 blobs are kept"
            );
        }
        kept
    })
}

/// Whether `root`, a folder of cached blobs, holds a list ([`FILE`]) to make
/// the samplers in, unless turned off.
pub(crate) fn listed_at(root: &std::path::Path) -> bool {
    wanted() && root.join(FILE).is_file()
}

/// What the static samplers' order adds to the identity of the pipelines'
/// warm manifest (`super::manifest`): the list's order (append-only, so a
/// blob made under it stays valid) or the order pipelines happen to be made.
pub(crate) fn identity() -> &'static [u8] {
    if on() {
        b"sampler list order"
    } else {
        b"unordered"
    }
}

fn path() -> Option<PathBuf> {
    super::super::blobs::dir().map(|d| d.join(FILE))
}

/// Makes the samplers of the list, in its order: called when the host device
/// is made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    if !on() {
        tracing::info!("static samplers: in the order pipelines are made (LARP_SAMPLER_ORDER=0)");
        return;
    }
    let began = Instant::now();
    let listed: Vec<Words> = path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|text| text.lines().filter_map(parse).collect())
        .unwrap_or_default();
    let (samplers, pipelines) = make(device, &listed, false);
    tracing::info!(
        samplers,
        pipelines,
        ms = began.elapsed().as_millis() as u64,
        "static samplers: made first, in the order of the cache's list, each in a pipeline of its own"
    );
}

/// A pipeline with these static samplers is about to be made: those not yet
/// made in this process are made now and added to the list.
pub(crate) fn know(device: &ID3D12Device, samplers: &[StaticSampler]) {
    if samplers.is_empty() || !on() {
        return;
    }
    let words: Vec<Words> = samplers.iter().map(words).collect();
    {
        let seen = SEEN.read().unwrap_or_else(|e| e.into_inner());
        if seen
            .as_ref()
            .is_some_and(|seen| words.iter().all(|w| seen.contains(w)))
        {
            return;
        }
    }
    make(device, &words, true);
}

/// As [`know`], for one of larp's own static samplers (its passes'
/// root signatures: frame generation, planes, sharpening).
pub(crate) fn know_desc(device: &ID3D12Device, d: &D3D12_STATIC_SAMPLER_DESC) {
    know(
        device,
        &[StaticSampler {
            filter: d.Filter.0 as u32,
            address: [
                d.AddressU.0 as u32,
                d.AddressV.0 as u32,
                d.AddressW.0 as u32,
            ],
            mip_lod_bias: d.MipLODBias,
            max_anisotropy: d.MaxAnisotropy,
            comparison: d.ComparisonFunc.0 as u32,
            border: d.BorderColor.0 as u32,
            min_lod: d.MinLOD,
            max_lod: d.MaxLOD,
        }],
    );
}

/// Makes those of `given` this process has not made yet, in order, and with
/// `add` writes them at the end of the list. How many samplers and pipelines
/// this process has made in all.
fn make(device: &ID3D12Device, given: &[Words], add: bool) -> (usize, usize) {
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(|| Made {
        known: HashSet::new(),
        kept: Vec::new(),
        pipelines: Vec::new(),
    });
    let mut new = Vec::new();
    for w in given {
        if made.known.insert(*w) {
            new.push(*w);
        }
    }
    for w in &new {
        match pipeline_with(device, w) {
            Ok((root, pipeline)) => {
                made.kept.push(root);
                made.pipelines.push(pipeline);
            }
            Err(e) => {
                tracing::warn!(error = %e, sampler = line(w), "static samplers: one got no pipeline of its own");
                // Its place is still fixed where root signatures make samplers
                // (vkd3d-proton without the descriptor-heap path).
                match root_with(device, w) {
                    Ok(root) => made.kept.push(root),
                    Err(e) => {
                        tracing::warn!(error = %e, sampler = line(w), "static samplers: one was refused")
                    }
                }
            }
        }
    }
    if add && !new.is_empty() {
        let text: String = new.iter().map(|w| line(w) + "\n").collect();
        if let Err(e) = append(&text) {
            tracing::warn!(error = %e, "static samplers: the list was not written; their order is this run's own");
        } else {
            tracing::debug!(
                added = new.len(),
                "static samplers: new ones added to the list"
            );
        }
    }
    let counts = (made.known.len(), made.pipelines.len());
    SEEN.write()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .extend(new);
    counts
}

/// Appends `text` to the list, on a line of its own.
fn append(text: &str) -> std::io::Result<()> {
    let path = path().ok_or_else(|| std::io::Error::other("no pipeline cache folder"))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // A list cut short in the middle of a line (a run killed while it wrote)
    // must not glue the next sampler to it.
    let torn = std::fs::read(&path).is_ok_and(|b| b.last().is_some_and(|&c| c != b'\n'));
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    if torn {
        file.write_all(b"\n")?;
    }
    file.write_all(text.as_bytes())
}

/// What `super::super::host` gives the host for `s`.
fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

fn line(w: &Words) -> String {
    w.iter()
        .map(|v| format!("{v:x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse(line: &str) -> Option<Words> {
    let mut words = [0u32; 10];
    let mut given = line.split_ascii_whitespace();
    for w in &mut words {
        *w = u32::from_str_radix(given.next()?, 16).ok()?;
    }
    given.next().is_none().then_some(words)
}

/// A root signature with the one static sampler `w`.
fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = sampler_desc(w);
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description points at `sampler`, which lives through the call.
    unsafe { create_root(device, &desc) }
}

/// [`pipeline_with`]'s shaders: one samples through `s0`, the other compares
/// through it (for a sampler with a comparison filter); either writes what it
/// read, so that the compiler keeps the sampler.
const SAMPLE_SOURCE: &str = r"
Texture2D<float4> t : register(t0);
RWByteAddressBuffer o : register(u0);
SamplerState s : register(s0);
[numthreads(1, 1, 1)]
void main() { o.Store(0, asuint(t.SampleLevel(s, float2(0.5, 0.5), 0.0).x)); }
";
const COMPARE_SOURCE: &str = r"
Texture2D<float> t : register(t0);
RWByteAddressBuffer o : register(u0);
SamplerComparisonState s : register(s0);
[numthreads(1, 1, 1)]
void main() { o.Store(0, asuint(t.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.5))); }
";

/// The code of [`pipeline_with`]'s shader, compiled once per process.
fn sampling_code(compare: bool) -> Option<&'static [u8]> {
    static SAMPLE: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    static COMPARE: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    let (cell, source) = if compare {
        (&COMPARE, COMPARE_SOURCE)
    } else {
        (&SAMPLE, SAMPLE_SOURCE)
    };
    cell.get_or_init(|| {
        crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .inspect_err(|e| tracing::warn!(error = %e, compare, "static samplers: the pipelines' shader did not compile"))
            .ok()
    })
    .as_deref()
}

/// A compute pipeline that samples through the one static sampler `w`, and
/// its root signature: the driver gives `w` its place when it compiles it.
/// Never run.
fn pipeline_with(
    device: &ID3D12Device,
    w: &Words,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    // The filter's reduction type (bits 7-8) is D3D12_FILTER_REDUCTION_TYPE_COMPARISON.
    let compare = (w[0] >> 7) & 3 == 1;
    let code = sampling_code(compare).ok_or_else(windows::core::Error::empty)?;
    let sampler = sampler_desc(w);
    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                ..Default::default()
            },
        },
    };
    // SAFETY: the descriptions point at locals that live through the calls;
    // the pipeline's description borrows `root` without a reference of its
    // own, and `root` outlives the call.
    unsafe {
        let root = create_root(device, &desc)?;
        let pipeline_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pipeline = device.CreateComputePipelineState(&pipeline_desc)?;
        Ok((root, pipeline))
    }
}

/// Serializes `desc` and makes the root signature.
///
/// # Safety
/// `desc`'s pointers must be valid through the call.
unsafe fn create_root(
    device: &ID3D12Device,
    desc: &D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> windows::core::Result<ID3D12RootSignature> {
    // SAFETY: the caller's pointers are valid; the blob is read in full
    // before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(desc, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

/// `w` as the host is given it, at `s0`, seen by every stage.
fn sampler_desc(w: &Words) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_reads_back_as_its_sampler() {
        let w: Words = [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0x4140_0000];
        assert_eq!(parse(&line(&w)), Some(w));
        assert_eq!(parse("15 3 3"), None);
        assert_eq!(parse("15 3 3 3 0 1 1 0 0 41400000 7"), None);
        assert_eq!(parse(""), None);
    }
}
