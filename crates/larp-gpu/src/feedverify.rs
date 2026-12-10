//! The fed heap's verifier (`LARP_FEED_VERIFY`, diagnostic): a compute
//! pass, ahead of a graphics submission, that compares the direct feed's
//! buffer with the copies' buffer over the 256-byte blocks the direct feed
//! wrote since the last pass, the card's own ranges left out
//! (`crate::heapfeed::verify_take`). It counts the 16-byte chunks compared
//! and those that differ, and keeps the first 64 differences, in a
//! write-back buffer the CPU reads for the report
//! (`crate::heapfeed`'s `verify_report`).

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

pub(crate) const SOURCE: &str = r#"
RWByteAddressBuffer outc : register(u0);
RWByteAddressBuffer direct : register(u1);
RWByteAddressBuffer copies : register(u2);
ByteAddressBuffer mask : register(t0);
cbuffer P : register(b0) {
    uint len;
    uint nown;
    uint groups_x;
    uint pad;
    uint4 own[8];
};
groupshared uint g_compared;
groupshared uint g_any;
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    uint group = gid.y * groups_x + gid.x;
    // A group covers 4 KiB: 16 blocks, one mask bit each.
    uint first = group * 16;
    uint bits = (mask.Load((first >> 5) * 4) >> (first & 31)) & 0xffff;
    if (bits == 0) {
        return;
    }
    if (gi == 0) {
        g_compared = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint off = (group * 256 + gi) * 16;
    bool take = off < len && ((bits >> (gi >> 4)) & 1) != 0;
    for (uint i = 0; i < 8; i++) {
        if (i < nown) {
            uint a = (i & 1) == 0 ? own[i >> 1].x : own[i >> 1].z;
            uint b = (i & 1) == 0 ? own[i >> 1].y : own[i >> 1].w;
            if (off + 16 > a && off < b) {
                take = false;
            }
        }
    }
    if (take) {
        InterlockedAdd(g_compared, 1);
        uint4 d = direct.Load4(off);
        uint4 c = copies.Load4(off);
        if (any(d != c)) {
            uint k;
            outc.InterlockedAdd(4, 1, k);
            if (k < 64) {
                uint at = 64 + k * 36;
                outc.Store(at, off);
                outc.Store4(at + 4, d);
                outc.Store4(at + 20, c);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && g_compared != 0) {
        outc.InterlockedAdd(0, g_compared);
    }
}
"#;

/// Root constants: len, nown, groups_x, pad, then 8 own ranges (16 words).
pub(crate) const CONSTANTS: u32 = 20;
/// The out buffer: 16 words of counters, then 64 differences of 9 words.
pub(crate) const OUT_BYTES: u64 = 4 * (16 + 9 * 64);

pub(crate) struct Pipeline {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
}
// SAFETY: D3D12 root signatures and pipeline states are free-threaded.
unsafe impl Send for Pipeline {}
// SAFETY: as above.
unsafe impl Sync for Pipeline {}

pub(crate) fn pipeline(device: &ID3D12Device) -> Option<&'static Pipeline> {
    static P: OnceLock<Option<Pipeline>> = OnceLock::new();
    P.get_or_init(|| match build(device) {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!(error = ?e, "the fed graphics heap's verifier: no compute pipeline; no compares");
            None
        }
    })
    .as_ref()
}

fn build(device: &ID3D12Device) -> windows::core::Result<Pipeline> {
    let bytecode = crate::host::compile(SOURCE, s!("main"), s!("cs_5_1"))?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, CONSTANTS),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        ],
    )?;
    // SAFETY: a live root signature and compiled bytecode.
    let pso = unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytecode.as_ptr().cast(), BytecodeLength: bytecode.len() },
            ..Default::default()
        })?
    };
    crate::host::name(&pso, || "larp fed heap verifier cs".into());
    Ok(Pipeline { root, pso })
}

/// Dispatch size for a heap of `len` bytes: groups of 4 KiB, in rows of
/// at most 32768.
pub(crate) fn groups(len: u64) -> (u32, u32) {
    let n = len.div_ceil(4096).max(1) as u32;
    let x = n.min(32768);
    (x, n.div_ceil(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_cover_the_heap() {
        assert_eq!(groups(4096), (1, 1));
        assert_eq!(groups(0xae0_0000), (32768, 2));
        let (x, y) = groups(0xae0_0000);
        assert!(u64::from(x) * u64::from(y) * 4096 >= 0xae0_0000);
    }

    #[test]
    fn shader_compiles() {
        match crate::host::compile(SOURCE, s!("main"), s!("cs_5_1")) {
            Ok(b) => assert_eq!(&b[..4], b"DXBC"),
            Err(e) if crate::host::on_wine() && e.code() == windows::Win32::Foundation::E_NOTIMPL => {}
            Err(e) => panic!("verifier shader: {e:?}"),
        }
    }
}
