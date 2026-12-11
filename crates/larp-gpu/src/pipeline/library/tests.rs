use std::fs;
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::{
    CloseHandle as WinCloseHandle, D3D12_ERROR_ADAPTER_NOT_FOUND,
    D3D12_ERROR_DRIVER_VERSION_MISMATCH, D3D12_ERROR_INVALID_REDIST, E_ABORT, E_INVALIDARG,
    WAIT_OBJECT_0,
};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter3, IDXGIFactory6,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};

use super::*;
use crate::host;
use crate::pipeline::blobs::{
    self, Found, LibraryLoad, Scope, Store, WindowsIdentity, cached_blob, name as blob_name,
    parse_hex_key_16, path_of, pipeline_in, write_with_index,
};

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static NONCE: AtomicU64 = AtomicU64::new(0);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = NONCE.fetch_add(1, Ordering::Relaxed);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!(
                "larp-plib-{tag}-{}-{stamp}-{seq}",
                std::process::id()
            ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn header_and_index_encode_decode_roundtrip() {
    let d3d_blob = b"synthetic serialized D3D12 pipeline library payload";
    let k1 = [0x11; 16];
    let k2 = [0x02; 16];
    let w1 = [0xAA; 16];
    let w2 = [0x55; 16];
    let stamp = [0x7C; 32];

    // Unsorted with duplicates: encoder must sort and deduplicate deterministically.
    let encoded = encode_library(d3d_blob, &[k1, k2, k1], &[w1, w2, w1], Some(stamp));
    assert_eq!(&encoded[..8], b"VICPLIB1");
    assert_eq!(
        u64::from_le_bytes(encoded[8..16].try_into().unwrap()),
        d3d_blob.len() as u64
    );
    assert_eq!(u32::from_le_bytes(encoded[32..36].try_into().unwrap()), 2);
    assert_eq!(u32::from_le_bytes(encoded[36..40].try_into().unwrap()), 2);
    assert_eq!(&encoded[40..72], &stamp);
    assert!(
        encoded[88..128].iter().all(|&b| b == 0),
        "40 reserved header bytes must be zero"
    );
    assert_eq!(encoded.len(), HEADER_SIZE + d3d_blob.len() + 4 * 16);

    let decoded = decode_library(&encoded).expect("valid VICPLIB1 must decode");
    assert_eq!(decoded.header.d3d_blob_len, d3d_blob.len() as u64);
    assert_eq!(decoded.header.stored_count, 2);
    assert_eq!(decoded.header.warm_count, 2);
    assert_eq!(decoded.header.warm_stamp, stamp);
    assert_eq!(decoded.d3d_blob, d3d_blob);
    assert_eq!(decoded.stored_names, vec![k2, k1]);
    assert_eq!(decoded.warm_keys, vec![w2, w1]);

    // When warm_stamp is None (e.g. translator_stamp unavailable), warm_keys are omitted.
    let no_stamp = encode_library(d3d_blob, &[k1], &[w1, w2], None);
    let decoded_none = decode_library(&no_stamp).expect("valid VICPLIB1 without warm_stamp");
    assert_eq!(decoded_none.header.warm_stamp, [0u8; 32]);
    assert_eq!(decoded_none.header.warm_count, 0);
    assert!(decoded_none.warm_keys.is_empty());
    assert_eq!(decoded_none.stored_names, vec![k1]);

    // Verify UTF-16 hex conversion and switch/error helpers.
    let id = parse_hex_key_16("0123456789abcdefdeadbeefcafef00d").unwrap();
    let utf16 = hex_utf16(&id);
    assert_eq!(utf16[32], 0);
    assert_eq!(
        String::from_utf16(&utf16[..32]).unwrap(),
        "0123456789abcdefdeadbeefcafef00d"
    );

    assert!(library_switch(None));
    assert!(library_switch(Some("1")));
    assert!(library_switch(Some("")));
    assert!(!library_switch(Some("0")));
    assert!(!library_switch(Some(" 0 ")));
    assert!(!library_switch(Some("off")));
    assert!(!library_switch(Some("OFF")));

    assert_eq!(
        describe_open_error(D3D12_ERROR_DRIVER_VERSION_MISMATCH),
        "D3D12_ERROR_DRIVER_VERSION_MISMATCH"
    );
    assert_eq!(
        describe_open_error(D3D12_ERROR_ADAPTER_NOT_FOUND),
        "D3D12_ERROR_ADAPTER_NOT_FOUND"
    );
    assert_eq!(
        describe_open_error(D3D12_ERROR_INVALID_REDIST),
        "D3D12_ERROR_INVALID_REDIST"
    );
    assert_eq!(describe_open_error(E_INVALIDARG), "E_INVALIDARG");
}

#[test]
fn corruption_and_truncation_fail_open() {
    let valid = encode_library(
        b"d3d12 serialized bytes",
        &[[0x10; 16], [0x20; 16]],
        &[[0x30; 16]],
        Some([0x44; 32]),
    );

    // Shorter than 128-byte header.
    assert!(decode_library(&[]).is_err());
    assert!(decode_library(&valid[..HEADER_SIZE - 1]).is_err());

    // Magic mismatch.
    let mut bad_magic = valid.clone();
    bad_magic[7] = b'2';
    assert_eq!(decode_library(&bad_magic).err(), Some("magic mismatch"));

    // Non-zero reserved byte.
    let mut bad_reserved = valid.clone();
    bad_reserved[100] = 1;
    assert_eq!(
        decode_library(&bad_reserved).err(),
        Some("non-zero reserved header bytes")
    );

    // Truncated payload and trailing bytes.
    assert_eq!(
        decode_library(&valid[..valid.len() - 1]).err(),
        Some("truncated pipeline library payload")
    );
    let mut trailing = valid.clone();
    trailing.push(0);
    assert_eq!(
        decode_library(&trailing).err(),
        Some("unexpected trailing bytes in pipeline library")
    );

    // Huge d3d_blob_len overflow / truncation.
    let mut huge_len = valid.clone();
    huge_len[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(decode_library(&huge_len).is_err());

    // Bit-flip in d3d_blob triggers BLAKE3-128 mismatch.
    let mut bad_blob = valid.clone();
    bad_blob[HEADER_SIZE] ^= 0x01;
    assert_eq!(
        decode_library(&bad_blob).err(),
        Some("d3d_blob BLAKE3-128 checksum mismatch")
    );

    // Bit-flip in stored_names or warm_keys triggers index BLAKE3-128 mismatch.
    let mut bad_index = valid.clone();
    *bad_index.last_mut().unwrap() ^= 0x80;
    assert_eq!(
        decode_library(&bad_index).err(),
        Some("index BLAKE3-128 checksum mismatch")
    );

    // On-disk corrupt / truncated graphics.plib must fail open without panicking.
    let scratch = Scratch::new("corrupt");
    let scoped = scratch.0.join("scoped");
    fs::create_dir_all(&scoped).unwrap();
    fs::write(scoped.join(GRAPHICS_FILE), &bad_blob).unwrap();

    let backend = LibraryBackend::new(Some(scoped.clone()), Some(Some([0x44; 32])));
    assert!(!backend.warm_graphics_on_disk(&[0x30; 16]));
    assert!(!backend.graphics.has_stored(&[0x10; 16]));
    drop(backend);

    // Truncated 10-byte file (< 128-byte header) also fails open cleanly.
    fs::write(scoped.join(GRAPHICS_FILE), b"short").unwrap();
    let backend_short = LibraryBackend::new(Some(scoped), Some(Some([0x44; 32])));
    assert!(!backend_short.warm_graphics_on_disk(&[0x30; 16]));
}

#[test]
fn warm_stamp_invalidation_clears_warm_keys_and_preserves_stored_names() {
    let base_host = HostStamp {
        mesh_shaders: true,
        depth_bounds: true,
        is_amd: false,
    };
    let tr_a = [0x11; 32];
    let tr_b = [0x22; 32];
    let rep_a = [0x33; 32];
    let rep_b = [0x44; 32];

    // translator_stamp() == None disables warm_stamp completely.
    assert_eq!(
        compute_warm_stamp(None, rep_a, base_host, "", false, ""),
        None
    );

    let s_base = compute_warm_stamp(Some(tr_a), rep_a, base_host, "", false, "").unwrap();

    // Every input component must alter warm_stamp.
    assert_ne!(
        s_base,
        compute_warm_stamp(Some(tr_b), rep_a, base_host, "", false, "").unwrap()
    );
    assert_ne!(
        s_base,
        compute_warm_stamp(Some(tr_a), rep_b, base_host, "", false, "").unwrap()
    );
    assert_ne!(
        s_base,
        compute_warm_stamp(
            Some(tr_a),
            rep_a,
            HostStamp {
                mesh_shaders: false,
                ..base_host
            },
            "",
            false,
            "",
        )
        .unwrap()
    );
    assert_ne!(
        s_base,
        compute_warm_stamp(
            Some(tr_a),
            rep_a,
            HostStamp {
                depth_bounds: false,
                ..base_host
            },
            "",
            false,
            "",
        )
        .unwrap()
    );
    assert_ne!(
        s_base,
        compute_warm_stamp(
            Some(tr_a),
            rep_a,
            HostStamp {
                is_amd: true,
                ..base_host
            },
            "",
            false,
            "",
        )
        .unwrap()
    );
    assert_ne!(
        s_base,
        compute_warm_stamp(Some(tr_a), rep_a, base_host, "0123456789abcdef", false, "").unwrap()
    );
    assert_ne!(
        s_base,
        compute_warm_stamp(Some(tr_a), rep_a, base_host, "", true, "").unwrap()
    );
    assert_ne!(
        s_base,
        compute_warm_stamp(Some(tr_a), rep_a, base_host, "", false, "fedcba9876543210").unwrap()
    );
    // Normalization makes hash lists case- and order-insensitive.
    assert_eq!(
        compute_warm_stamp(
            Some(tr_a),
            rep_a,
            base_host,
            "FEDCBA9876543210, 0123456789abcdef",
            false,
            "",
        ),
        compute_warm_stamp(
            Some(tr_a),
            rep_a,
            base_host,
            "0123456789abcdef,fedcba9876543210",
            false,
            "",
        )
    );

    // Persist a graphics.plib with s_base, stored_names, and warm_keys.
    let scratch = Scratch::new("warm-stamp");
    let scoped = scratch.0.join("scoped");
    fs::create_dir_all(&scoped).unwrap();
    let stored_a = [0xA1; 16];
    let stored_b = [0xB2; 16];
    let warm_a = [0xC3; 16];
    let warm_b = [0xD4; 16];
    let bytes = encode_library(
        b"mock d3d library payload",
        &[stored_a, stored_b],
        &[warm_a, warm_b],
        Some(s_base),
    );
    fs::write(scoped.join(GRAPHICS_FILE), &bytes).unwrap();

    // Matching warm_stamp: both warm_keys and stored_names are populated.
    let matching = LibraryBackend::new(Some(scoped.clone()), Some(Some(s_base)));
    assert!(matching.warm_graphics_on_disk(&warm_a));
    assert!(matching.warm_graphics_on_disk(&warm_b));
    assert!(!matching.warm_graphics_on_disk(&[0xEE; 16]));
    assert!(matching.graphics.has_stored(&stored_a));
    assert!(matching.graphics.has_stored(&stored_b));
    drop(matching);

    // Changed warm_stamp: warm_keys starts empty while stored_names stays active!
    let s_changed = compute_warm_stamp(Some(tr_b), rep_a, base_host, "", false, "").unwrap();
    let mismatched = LibraryBackend::new(Some(scoped.clone()), Some(Some(s_changed)));
    assert!(!mismatched.warm_graphics_on_disk(&warm_a));
    assert!(!mismatched.warm_graphics_on_disk(&warm_b));
    assert!(
        mismatched.graphics.has_stored(&stored_a),
        "stored_names must survive warm_stamp invalidation"
    );
    assert!(mismatched.graphics.has_stored(&stored_b));
    drop(mismatched);

    // Disabled warm_stamp (None): warm_keys starts empty while stored_names stays active.
    let disabled_stamp = LibraryBackend::new(Some(scoped), Some(None));
    assert!(!disabled_stamp.warm_graphics_on_disk(&warm_a));
    assert!(disabled_stamp.graphics.has_stored(&stored_a));
}

#[test]
fn atomic_swap_preserves_mapped_views_and_cleans_up() {
    let scratch = Scratch::new("atomic-swap");
    let scoped = scratch.0.join("scoped");
    let domain = Domain::new("graphics", GRAPHICS_FILE, Some(scoped.clone()), true, None);

    let v1 = encode_library(b"version-1-payload", &[[0x01; 16]], &[], Some([0x11; 32]));
    let v2 = encode_library(
        b"version-2-longer-payload",
        &[[0x01; 16], [0x02; 16]],
        &[[0xAA; 16]],
        Some([0x11; 32]),
    );
    let v3 = encode_library(
        b"version-3-final-payload-bytes",
        &[[0x01; 16], [0x02; 16], [0x03; 16]],
        &[[0xAA; 16], [0xBB; 16]],
        Some([0x11; 32]),
    );

    domain.write_atomic(&scoped, &v1).unwrap();
    let plib_path = scoped.join(GRAPHICS_FILE);
    assert!(plib_path.is_file());

    // Map v1 with FILE_SHARE_DELETE + CreateFileMappingW + MapViewOfFile, then
    // perform TWO consecutive atomic swaps while v1 remains mapped!
    let mapped_v1 = MappedFile::open(&plib_path).unwrap();
    assert_eq!(mapped_v1.as_slice(), v1.as_slice());
    assert_eq!(
        (mapped_v1.as_slice().as_ptr() as usize + HEADER_SIZE) % 128,
        0,
        "d3d_blob at offset 128 inside MapViewOfFile must be 128-byte aligned"
    );

    domain.write_atomic(&scoped, &v2).unwrap();
    domain.write_atomic(&scoped, &v3).unwrap();

    // Old mapping still sees intact v1 bytes; new mapping sees intact v3 bytes.
    assert_eq!(mapped_v1.as_slice(), v1.as_slice());
    let mapped_v3 = MappedFile::open(&plib_path).unwrap();
    assert_eq!(mapped_v3.as_slice(), v3.as_slice());
    drop(mapped_v3);
    drop(mapped_v1);
    drop(domain);

    // After mappings and domain drop, only `graphics.plib` remains (no .tmp or .old).
    let remaining: Vec<String> = fs::read_dir(&scoped)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(remaining, vec![GRAPHICS_FILE.to_owned()]);
}

#[test]
fn windows_identity_none_never_touches_disk_and_store_index_skips_unindexed_io() {
    let scratch = Scratch::new("no-identity");
    let untouched = scratch.0.join("must-not-be-created");

    // Scope::NativeWindows(None) + LibraryBackend::new(None, ...) must never touch disk.
    let store_none = Store::new(
        &untouched,
        Scope::NativeWindows(None),
        blobs::RETAINED_TEST_CAP,
    );
    let lib_none = LibraryBackend::new(None, Some(Some([0x99; 32])));
    assert!(!lib_none.warm_graphics_on_disk(&[0x11; 16]));
    lib_none.flush();
    assert!(!store_none.on_disk("0123456789abcdef0123456789abcdef"));
    assert!(
        !untouched.exists(),
        "WindowsIdentity=None must never create directories or files"
    );

    // Store::new on a non-existent scoped directory must NOT create directories either.
    let identity = WindowsIdentity {
        adapter: [0x5A; 32],
        driver: 0x0001_0002_0003_0004,
        pix: false,
    };
    let cold_root = scratch.0.join("cold-root");
    let cold_store = Store::new(
        &cold_root,
        Scope::NativeWindows(Some(identity)),
        blobs::RETAINED_TEST_CAP,
    );
    assert!(
        !cold_root.exists(),
        "Store::new scan must not create missing cache directories"
    );
    let key_a = "0a112233445566778899aabbccddeeff";
    let key_b = "fb112233445566778899aabbccddeeff";
    assert!(!cold_store.on_disk(key_a));
    assert!(matches!(blobs::read(&cold_store, key_a), Found::Absent));

    // Write key_a updating known_on_disk, and create an unindexed file after Store::new
    // plus noise files/dirs (`zz`, short file) to verify Store::new & known_on_disk behavior.
    let entries_dir = cold_store.entries.as_ref().unwrap().clone();
    write_with_index(&entries_dir, key_a, b"driver blob payload A", false, None);
    // `cold_store` still has empty `known_on_disk`, so it skips fs::metadata / fs::read!
    assert!(
        !cold_store.on_disk(key_a),
        "empty known_on_disk must short-circuit without hitting fs::metadata"
    );
    assert!(matches!(blobs::read(&cold_store, key_a), Found::Absent));

    // Add noise: invalid hex dir `zz`, uppercase dir, and a truncated <= HEADER file for key_b.
    fs::create_dir_all(entries_dir.join("zz")).unwrap();
    fs::write(entries_dir.join("zz").join(&key_b[2..]), vec![0u8; 64]).unwrap();
    let b_path = path_of(&entries_dir, key_b);
    fs::create_dir_all(b_path.parent().unwrap()).unwrap();
    fs::write(&b_path, vec![0u8; 32]).unwrap(); // == HEADER (not > HEADER)

    // Fresh Store::new scans 00..ff and indexes only key_a (len > HEADER).
    let scanned = Store::new(
        &cold_root,
        Scope::NativeWindows(Some(identity)),
        blobs::RETAINED_TEST_CAP,
    );
    assert!(scanned.on_disk(key_a));
    assert!(
        matches!(blobs::read(&scanned, key_a), Found::Blob(ref b) if &**b == b"driver blob payload A")
    );
    assert!(!scanned.on_disk(key_b));
}

const CS_SOURCE: &str = "
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    output.Store(4 * id.x, 5 * id.x + 7);
}
";

const VS_SOURCE: &str = "
float4 main(uint vid : SV_VertexID) : SV_Position {
    float x = (vid & 1) ? 1.0 : -1.0;
    float y = (vid & 2) ? 1.0 : -1.0;
    return float4(x, y, 0.0, 1.0);
}
";

const PS_SOURCE: &str = "
float4 main() : SV_Target0 {
    return float4(0.25, 0.5, 0.75, 1.0);
}
";

const WORDS: usize = 64;
const BYTES: u64 = size_of::<[u32; WORDS]>() as u64;

fn select_high_perf_hardware_device() -> (ID3D12Device, WindowsIdentity) {
    assert!(!host::on_wine(), "this test requires native Windows");
    // SAFETY: enumerates adapters by HIGH_PERFORMANCE preference and creates a D3D12 device.
    unsafe {
        let factory: IDXGIFactory6 =
            CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("CreateDXGIFactory2");
        let mut idx = 0u32;
        while let Ok(adapter) = factory
            .EnumAdapterByGpuPreference::<IDXGIAdapter3>(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
        {
            idx += 1;
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_ok()
                && let Some(device) = device
                && let Some(identity) = host::windows_pipeline_identity(&adapter, false)
            {
                let name = String::from_utf16_lossy(&desc.Description);
                eprintln!(
                    "Selected HIGH_PERFORMANCE D3D12 adapter: {} (driver {:016x})",
                    name.trim_end_matches('\0'),
                    identity.driver
                );
                return (device, identity);
            }
        }
    }
    panic!("no native Windows D3D12 hardware adapter with persistent identity found");
}

fn make_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let mut resource = None;
    // SAFETY: valid buffer description and out-pointer.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                None,
                &mut resource,
            )
            .unwrap();
    }
    resource.unwrap()
}

fn dispatch_and_readback(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
) -> [u32; WORDS] {
    let output = make_buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let readback = make_buffer(
        device,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let list_type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    // SAFETY: resources, queue, list, and PSO outlive fence completion.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: list_type,
                ..Default::default()
            })
            .unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type).unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, list_type, &allocator, pso)
            .unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        list.SetComputeRootSignature(root);
        list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[host::transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &output, 0, BYTES);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        let waited = WaitForSingleObject(event, 10_000);
        WinCloseHandle(event).unwrap();
        assert_eq!(waited, WAIT_OBJECT_0);
        device.GetDeviceRemovedReason().unwrap();

        let mut mapped = std::ptr::null_mut();
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: BYTES as usize,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        let words = mapped.cast::<[u32; WORDS]>().read_unaligned();
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        words
    }
}

fn default_graphics_desc(
    root: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        SrcBlend: D3D12_BLEND_ONE,
        DestBlend: D3D12_BLEND_ZERO,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ONE,
        DestBlendAlpha: D3D12_BLEND_ZERO,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        LogicOp: D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        ..Default::default()
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed raw COM interface pointer; `ManuallyDrop` never releases it.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs.as_ptr().cast(),
            BytecodeLength: vs.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps.as_ptr().cast(),
            BytecodeLength: ps.len(),
        },
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC::default(),
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: rtv_formats,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    }
}

#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

#[repr(C)]
struct GraphicsStream {
    root: Sub<*mut core::ffi::c_void>,
    vs: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    blend: Sub<D3D12_BLEND_DESC>,
    mask: Sub<u32>,
    raster: Sub<D3D12_RASTERIZER_DESC>,
    targets: Sub<D3D12_RT_FORMAT_ARRAY>,
    samples: Sub<DXGI_SAMPLE_DESC>,
    topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
}

fn make_graphics_stream(root: &ID3D12RootSignature, vs: &[u8], ps: &[u8]) -> GraphicsStream {
    let gfx = default_graphics_desc(root, vs, ps);
    GraphicsStream {
        root: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, gfx.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, gfx.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, gfx.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
        raster: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            gfx.RasterizerState,
        ),
        targets: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_RT_FORMAT_ARRAY {
                RTFormats: gfx.RTVFormats,
                NumRenderTargets: 1,
            },
        ),
        samples: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            gfx.SampleDesc,
        ),
        topology: Sub(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        ),
    }
}

#[test]
#[ignore = "requires a native Windows D3D12 hardware adapter with persistent identity"]
fn native_windows_pipeline_library_roundtrip_migration_and_concurrency() {
    let (device, identity) = select_high_perf_hardware_device();
    let device2: ID3D12Device2 = device
        .cast()
        .expect("ID3D12Device2 required for stream PSO");

    let compute_root = host::root_signature_from_params(
        &device,
        &[host::root_param_descriptor(
            D3D12_ROOT_PARAMETER_TYPE_UAV,
            0,
        )],
    )
    .unwrap();
    let graphics_root = host::root_signature_from_params(&device, &[]).unwrap();

    let cs_code = host::compile(CS_SOURCE, s!("main"), s!("cs_5_1")).unwrap();
    let vs_code = host::compile(VS_SOURCE, s!("main"), s!("vs_5_1")).unwrap();
    let ps_code = host::compile(PS_SOURCE, s!("main"), s!("ps_5_1")).unwrap();
    let expected_words: [u32; WORDS] = std::array::from_fn(|i| 5 * i as u32 + 7);

    let compute_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: `compute_root` outlives `compute_desc`; `ManuallyDrop` never releases it.
        pRootSignature: unsafe { std::mem::transmute_copy(&compute_root) },
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: cs_code.as_ptr().cast(),
            BytecodeLength: cs_code.len(),
        },
        ..Default::default()
    };
    let gfx_desc = default_graphics_desc(&graphics_root, &vs_code, &ps_code);

    let cs_name = blob_name("compute", b"u0", &[&cs_code], "");
    let cs_id = parse_hex_key_16(&cs_name).unwrap();
    let gfx_name = blob_name("graphics", b"empty", &[&vs_code, &ps_code], "rtv0=r8g8b8a8");
    let gfx_id = parse_hex_key_16(&gfx_name).unwrap();
    let stream_name = blob_name("stream", b"empty", &[&vs_code, &ps_code], "stream-rtv0");
    let stream_id = parse_hex_key_16(&stream_name).unwrap();
    let warm_gfx_key = [0xAA; 16];
    let warm_stream_key = [0xBB; 16];
    let stamp = [0x5E; 32];

    // -------------------------------------------------------------------------
    // 1. Cold StorePipeline + Serialize + mmap reload for Compute, Graphics, Stream
    // -------------------------------------------------------------------------
    let scratch = Scratch::new("hw-roundtrip");
    let scoped = blobs::native_windows_dir(&scratch.0, identity);

    {
        let backend = LibraryBackend::new(Some(scoped.clone()), Some(Some(stamp)));

        let cs_out = execute_with_library(
            &backend,
            cs_id,
            &cs_name,
            "compute",
            &LibraryLoad::Compute(&device, &compute_desc),
            false,
            None,
            || Found::Absent,
            |cached| {
                assert!(cached.is_none());
                // SAFETY: `compute_desc` references live root sig and bytecode.
                unsafe { device.CreateComputePipelineState(&compute_desc) }
            },
        )
        .unwrap();
        let cs_pso = match cs_out {
            LibraryOutcome::Compiled { pso, .. } => pso,
            _ => panic!("expected cold compute compile"),
        };
        assert_eq!(
            dispatch_and_readback(&device, &compute_root, &cs_pso),
            expected_words
        );

        let gfx_out = execute_with_library(
            &backend,
            gfx_id,
            &gfx_name,
            "graphics",
            &LibraryLoad::Graphics(&device, &gfx_desc),
            false,
            Some(warm_gfx_key),
            || Found::Absent,
            |cached| {
                assert!(cached.is_none());
                // SAFETY: `gfx_desc` references live root sig and bytecode.
                unsafe { device.CreateGraphicsPipelineState(&gfx_desc) }
            },
        )
        .unwrap();
        assert!(matches!(gfx_out, LibraryOutcome::Compiled { .. }));

        let mut stream = make_graphics_stream(&graphics_root, &vs_code, &ps_code);
        let stream_desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: size_of::<GraphicsStream>(),
            pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
        };
        let stream_out = execute_with_library(
            &backend,
            stream_id,
            &stream_name,
            "mesh",
            &LibraryLoad::Stream(&device, stream_desc),
            false,
            Some(warm_stream_key),
            || Found::Absent,
            |cached| {
                assert!(cached.is_none());
                // SAFETY: `stream` holds valid subobjects for the duration of the call.
                unsafe { device2.CreatePipelineState(&stream_desc) }
            },
        )
        .unwrap();
        assert!(matches!(stream_out, LibraryOutcome::Compiled { .. }));

        assert!(backend.any_dirty());
        backend.flush();
        assert!(!backend.any_dirty());
    }

    let compute_plib = scoped.join(COMPUTE_FILE);
    let graphics_plib = scoped.join(GRAPHICS_FILE);
    assert!(compute_plib.is_file() && graphics_plib.is_file());
    let bytes_c = fs::read(&compute_plib).unwrap();
    let bytes_g = fs::read(&graphics_plib).unwrap();
    let dec_c = decode_library(&bytes_c).unwrap();
    let dec_g = decode_library(&bytes_g).unwrap();
    assert_eq!(dec_c.header.stored_count, 1);
    assert_eq!(dec_g.header.stored_count, 2);
    assert_eq!(dec_g.header.warm_count, 2);

    // Reload from memory-mapped `.plib`: create closures must NOT be invoked!
    {
        let warm_backend = LibraryBackend::new(Some(scoped.clone()), Some(Some(stamp)));
        assert!(warm_backend.warm_graphics_on_disk(&warm_gfx_key));
        assert!(warm_backend.warm_graphics_on_disk(&warm_stream_key));

        // Warming pass skips already-stored graphics PSO without touching D3D12 create.
        let skipped = execute_with_library(
            &warm_backend,
            gfx_id,
            &gfx_name,
            "graphics",
            &LibraryLoad::Graphics(&device, &gfx_desc),
            true,
            Some(warm_gfx_key),
            || Found::Absent,
            |_| panic!("warming hit must skip creation"),
        )
        .unwrap();
        assert!(matches!(skipped, LibraryOutcome::PassedOver));

        let cs_reloaded = execute_with_library(
            &warm_backend,
            cs_id,
            &cs_name,
            "compute",
            &LibraryLoad::Compute(&device, &compute_desc),
            false,
            None,
            || Found::Absent,
            |_| panic!("compute PSO must load from compute.plib without compiling"),
        )
        .unwrap();
        let cs_pso = match cs_reloaded {
            LibraryOutcome::LoadedFromLibrary { pso, .. } => pso,
            _ => panic!("expected LoadedFromLibrary for compute"),
        };
        assert_eq!(
            dispatch_and_readback(&device, &compute_root, &cs_pso),
            expected_words
        );

        let gfx_reloaded = execute_with_library(
            &warm_backend,
            gfx_id,
            &gfx_name,
            "graphics",
            &LibraryLoad::Graphics(&device, &gfx_desc),
            false,
            Some(warm_gfx_key),
            || Found::Absent,
            |_| panic!("graphics PSO must load from graphics.plib without compiling"),
        )
        .unwrap();
        assert!(matches!(
            gfx_reloaded,
            LibraryOutcome::LoadedFromLibrary { .. }
        ));

        let mut stream = make_graphics_stream(&graphics_root, &vs_code, &ps_code);
        let stream_desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: size_of::<GraphicsStream>(),
            pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
        };
        let stream_reloaded = execute_with_library(
            &warm_backend,
            stream_id,
            &stream_name,
            "mesh",
            &LibraryLoad::Stream(&device, stream_desc),
            false,
            Some(warm_stream_key),
            || Found::Absent,
            |_| panic!("stream PSO must load via ID3D12PipelineLibrary1::LoadPipeline"),
        )
        .unwrap();
        assert!(matches!(
            stream_reloaded,
            LibraryOutcome::LoadedFromLibrary { .. }
        ));
    }

    // -------------------------------------------------------------------------
    // 2. D3D12_ERROR_DRIVER_VERSION_MISMATCH / E_INVALIDARG & BLAKE3 corrupt rebuild
    // -------------------------------------------------------------------------
    {
        // Tamper the D3D12 driver/version header inside d3d_blob while keeping a
        // valid VICPLIB1 BLAKE3-128 header so D3D12's CreatePipelineLibrary rejects it.
        let orig = fs::read(&compute_plib).unwrap();
        let dec = decode_library(&orig).unwrap();
        let mut tampered_d3d = dec.d3d_blob.to_vec();
        for b in tampered_d3d.iter_mut().take(64) {
            *b ^= 0xFF;
        }
        let reencoded = encode_library(
            &tampered_d3d,
            &dec.stored_names,
            &dec.warm_keys,
            Some(stamp),
        );
        fs::write(&compute_plib, reencoded).unwrap();

        // Also corrupt graphics.plib's raw payload so BLAKE3-128 fails pre-D3D12.
        let mut corrupt_gfx = fs::read(&graphics_plib).unwrap();
        corrupt_gfx[HEADER_SIZE] ^= 0x55;
        fs::write(&graphics_plib, corrupt_gfx).unwrap();

        let rebuilt = LibraryBackend::new(Some(scoped.clone()), Some(Some(stamp)));
        assert!(!rebuilt.warm_graphics_on_disk(&warm_gfx_key));

        let cs_rebuilt = execute_with_library(
            &rebuilt,
            cs_id,
            &cs_name,
            "compute",
            &LibraryLoad::Compute(&device, &compute_desc),
            false,
            None,
            || Found::Absent,
            |_| unsafe { device.CreateComputePipelineState(&compute_desc) },
        )
        .unwrap();
        assert!(matches!(cs_rebuilt, LibraryOutcome::Compiled { .. }));

        let gfx_rebuilt = execute_with_library(
            &rebuilt,
            gfx_id,
            &gfx_name,
            "graphics",
            &LibraryLoad::Graphics(&device, &gfx_desc),
            false,
            Some(warm_gfx_key),
            || Found::Absent,
            |_| unsafe { device.CreateGraphicsPipelineState(&gfx_desc) },
        )
        .unwrap();
        assert!(matches!(gfx_rebuilt, LibraryOutcome::Compiled { .. }));
        rebuilt.flush();
    }
    {
        // Verify the rebuilt libraries reload cleanly.
        let verify_rebuilt = LibraryBackend::new(Some(scoped.clone()), Some(Some(stamp)));
        let cs_loaded = execute_with_library(
            &verify_rebuilt,
            cs_id,
            &cs_name,
            "compute",
            &LibraryLoad::Compute(&device, &compute_desc),
            false,
            None,
            || Found::Absent,
            |_| panic!("rebuilt compute.plib must hit"),
        )
        .unwrap();
        assert!(matches!(
            cs_loaded,
            LibraryOutcome::LoadedFromLibrary { .. }
        ));
    }

    // -------------------------------------------------------------------------
    // 3. VICBLOB1 -> .plib migration without recompiling
    // -------------------------------------------------------------------------
    let mig_scratch = Scratch::new("hw-migrate");
    {
        let legacy_store = Store::new(
            &mig_scratch.0,
            Scope::NativeWindows(Some(identity)),
            blobs::RETAINED_TEST_CAP,
        );
        let _pso = pipeline_in(
            Some(&legacy_store),
            &cs_name,
            "compute",
            |cached| {
                assert!(cached.is_none());
                // SAFETY: `compute_desc` references live root sig and bytecode.
                unsafe { device.CreateComputePipelineState(&compute_desc) }
            },
            cached_blob,
        )
        .unwrap();
        blobs::end();
        let legacy_entry = path_of(legacy_store.entries.as_ref().unwrap(), &cs_name);
        assert!(legacy_entry.is_file(), "legacy VICBLOB1 file written");
    }
    let mig_scoped = blobs::native_windows_dir(&mig_scratch.0, identity);
    {
        let legacy_store = Store::new(
            &mig_scratch.0,
            Scope::NativeWindows(Some(identity)),
            blobs::RETAINED_TEST_CAP,
        );
        assert!(legacy_store.on_disk(&cs_name));
        let mig_backend = LibraryBackend::new(Some(mig_scoped.clone()), Some(Some(stamp)));
        let migrated = execute_with_library(
            &mig_backend,
            cs_id,
            &cs_name,
            "compute",
            &LibraryLoad::Compute(&device, &compute_desc),
            false,
            None,
            || blobs::read(&legacy_store, &cs_name),
            |cached| {
                let bytes = cached.expect("migration must supply the existing VICBLOB1 bytes");
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: ManuallyDrop::new(Some(compute_root.clone())),
                    CS: compute_desc.CS,
                    CachedPSO: D3D12_CACHED_PIPELINE_STATE {
                        pCachedBlob: bytes.as_ptr().cast(),
                        CachedBlobSizeInBytes: bytes.len(),
                    },
                    ..Default::default()
                };
                // SAFETY: root sig, shader, and cached blob stay live through creation.
                let res = unsafe { device.CreateComputePipelineState(&desc) };
                unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
                res
            },
        )
        .unwrap();
        assert!(matches!(migrated, LibraryOutcome::MigratedFromBlob { .. }));
        mig_backend.flush();
    }
    {
        // Now reload from migrated compute.plib with no VICBLOB1 fallback.
        let post_mig = LibraryBackend::new(Some(mig_scoped), Some(Some(stamp)));
        let loaded = execute_with_library(
            &post_mig,
            cs_id,
            &cs_name,
            "compute",
            &LibraryLoad::Compute(&device, &compute_desc),
            false,
            None,
            || Found::Absent,
            |_| panic!("migrated PSO must load directly from compute.plib"),
        )
        .unwrap();
        assert!(matches!(loaded, LibraryOutcome::LoadedFromLibrary { .. }));
    }

    // -------------------------------------------------------------------------
    // 4. Concurrent multi-thread StorePipeline + Serialize
    // -------------------------------------------------------------------------
    let conc_scratch = Scratch::new("hw-concurrent");
    let conc_scoped = blobs::native_windows_dir(&conc_scratch.0, identity);
    const N_SHADERS: usize = 16;
    let variants: Vec<(String, [u8; 16], Vec<u8>)> = (0..N_SHADERS)
        .map(|k| {
            let hlsl = format!(
                "RWByteAddressBuffer output : register(u0);
                 [numthreads(64, 1, 1)]
                 void main(uint3 id : SV_DispatchThreadID) {{
                     output.Store(4 * id.x, {} * id.x + {});
                 }}",
                k + 1,
                k * 3 + 1
            );
            let dxbc = host::compile(&hlsl, s!("main"), s!("cs_5_1")).unwrap();
            let nm = blob_name("compute", b"u0", &[&dxbc], &format!("v{k}"));
            let mut id = parse_hex_key_16(&nm).unwrap();
            // Force pairs of distinct shaders onto the same stripe bucket (id[0]) as well!
            id[0] = (k / 2) as u8;
            let forced_name: String = id.iter().map(|b| format!("{b:02x}")).collect();
            (forced_name, id, dxbc)
        })
        .collect();

    {
        let conc_backend = Arc::new(LibraryBackend::new(
            Some(conc_scoped.clone()),
            Some(Some(stamp)),
        ));
        let completed = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|s| {
            // Flusher thread concurrently serializing and atomically swapping compute.plib.
            let flush_backend = Arc::clone(&conc_backend);
            let flush_done = Arc::clone(&completed);
            s.spawn(move || {
                while flush_done.load(Ordering::Acquire) < 8 {
                    flush_backend.flush();
                    std::thread::yield_now();
                }
            });

            for t in 0..8usize {
                let worker_backend = Arc::clone(&conc_backend);
                let worker_done = Arc::clone(&completed);
                let dev = device.clone();
                let root = compute_root.clone();
                let items = &variants;
                s.spawn(move || {
                    for step in 0..N_SHADERS {
                        let idx = (t * 3 + step) % N_SHADERS;
                        let (ref nm, id, ref dxbc) = items[idx];
                        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            // SAFETY: `root` outlives `desc`.
                            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                            CS: D3D12_SHADER_BYTECODE {
                                pShaderBytecode: dxbc.as_ptr().cast(),
                                BytecodeLength: dxbc.len(),
                            },
                            ..Default::default()
                        };
                        let out = execute_with_library(
                            &worker_backend,
                            id,
                            nm,
                            "compute",
                            &LibraryLoad::Compute(&dev, &desc),
                            false,
                            None,
                            || Found::Absent,
                            |_| unsafe { dev.CreateComputePipelineState(&desc) },
                        )
                        .unwrap();
                        assert!(matches!(
                            out,
                            LibraryOutcome::Compiled { .. }
                                | LibraryOutcome::LoadedFromLibrary { .. }
                        ));
                    }
                    worker_done.fetch_add(1, Ordering::Release);
                });
            }
        });
        conc_backend.flush();
    }

    // Reload after concurrent StorePipeline + Serialize: all 16 must hit compute.plib.
    {
        let verify_conc = LibraryBackend::new(Some(conc_scoped), Some(Some(stamp)));
        for (nm, id, dxbc) in &variants {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: `compute_root` outlives `desc`.
                pRootSignature: unsafe { std::mem::transmute_copy(&compute_root) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxbc.as_ptr().cast(),
                    BytecodeLength: dxbc.len(),
                },
                ..Default::default()
            };
            let out = execute_with_library(
                &verify_conc,
                *id,
                nm,
                "compute",
                &LibraryLoad::Compute(&device, &desc),
                false,
                None,
                || Found::Absent,
                |_| panic!("all 16 concurrent compute PSOs must reload from compute.plib"),
            )
            .unwrap();
            assert!(matches!(out, LibraryOutcome::LoadedFromLibrary { .. }));
        }
    }
    let _ = E_ABORT;
    let _ = D3D12_ERROR_ADAPTER_NOT_FOUND;
    let _ = D3D12_ERROR_INVALID_REDIST;
}

#[test]
fn windy_real_plib_header_geometry_round_trips_exact_byte_sizes() {
    // Exact byte sizes observed on windy (compute.plib 14,450,180 B, stored=258;
    // graphics.plib 36,426 B, stored=7; warm_count=0).
    for &(blob_len, stored_count, expected_total) in &[
        (14_445_924usize, 258usize, 14_450_180usize),
        (36_186usize, 7usize, 36_426usize),
    ] {
        let blob: Vec<u8> = (0..blob_len).map(|i| ((i * 31) ^ 0xA5) as u8).collect();
        let stored: Vec<[u8; 16]> = (0..stored_count)
            .map(|i| {
                let mut id = [0u8; 16];
                id[..8].copy_from_slice(&(i as u64).to_le_bytes());
                id
            })
            .collect();
        let encoded = encode_library(&blob, &stored, &[], None);
        assert_eq!(encoded.len(), expected_total);
        let decoded = decode_library(&encoded).expect("valid VICPLIB1 header + checksums");
        assert_eq!(decoded.header.d3d_blob_len as usize, blob_len);
        assert_eq!(decoded.header.stored_count as usize, stored_count);
        assert_eq!(decoded.header.warm_count, 0);
        assert_eq!(decoded.d3d_blob.len(), blob_len);
        assert_eq!(decoded.d3d_blob, blob.as_slice());
        assert_eq!(decoded.stored_names.len(), stored_count);
    }
}

#[test]
fn preserve_rejected_file_saves_original_plib_and_never_clobbers_larger_backup() {
    let dir = std::env::temp_dir().join(format!(
        "larp-plib-preserve-rejected-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let plib_path = dir.join(COMPUTE_FILE);
    let rejected_path = dir.join(format!("{COMPUTE_FILE}.rejected"));

    // Write a 36,426-byte valid VICPLIB1 file (exact graphics.plib size on windy).
    let stored: Vec<[u8; 16]> = (1u8..=7).map(|k| [k; 16]).collect();
    let original = encode_library(&vec![0x5Au8; 36_186], &stored, &[], None);
    assert_eq!(original.len(), 36_426);
    std::fs::write(&plib_path, &original).unwrap();

    // First refusal renames compute.plib -> compute.plib.rejected intact.
    let saved = preserve_rejected_file(&dir, COMPUTE_FILE)
        .expect("rename succeeds")
        .expect("file existed");
    assert_eq!(saved, rejected_path);
    assert!(!plib_path.exists());
    assert_eq!(std::fs::read(&rejected_path).unwrap(), original);

    // Second refusal with a smaller file MUST NOT clobber the larger compute.plib.rejected!
    let smaller = encode_library(&vec![0x11u8; 256], &[[2u8; 16]; 1], &[], None);
    std::fs::write(&plib_path, &smaller).unwrap();
    let saved2 = preserve_rejected_file(&dir, COMPUTE_FILE)
        .expect("secondary rename succeeds")
        .expect("file existed");
    assert_ne!(saved2, rejected_path);
    assert_eq!(
        std::fs::read(&rejected_path).unwrap(),
        original,
        "larger .plib.rejected backup must remain untouched"
    );
    assert_eq!(std::fs::read(&saved2).unwrap(), smaller);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_load_pipeline_never_serializes_on_stripes_or_serialize_gate() {
    use std::sync::{Arc, Barrier};

    let domain = Arc::new(Domain::new(
        "graphics",
        GRAPHICS_FILE,
        None,
        true,
        Some(None),
    ));
    // Two distinct PSOs sharing the EXACT same stripe byte (0xAA).
    let id_a = [0xAA, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let id_b = [0xAA, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    domain.record_stored(id_a);
    domain.record_stored(id_b);

    // Hold BOTH `serialize_gate.write()` (simulating an active `flush()` `Serialize()`)
    // AND `stripes[0xAA].lock()` (simulating a concurrent `StorePipeline` on the same stripe).
    // If `try_load_existing_in_domain` acquired either lock around `Load*Pipeline`,
    // both worker threads would deadlock immediately!
    let _write_gate = domain.serialize_gate.write().unwrap();
    let _stripe_lock = domain.stripes[0xAA].lock().unwrap();

    // Barrier(2) inside `load_primary` proves BOTH threads execute `Load*Pipeline`
    // simultaneously rather than serially.
    let barrier = Arc::new(Barrier::new(2));
    let d1 = Arc::clone(&domain);
    let b1 = Arc::clone(&barrier);
    let t1 = std::thread::spawn(move || {
        try_load_existing_in_domain(
            &d1,
            &id_a,
            "aa0102030405060708090a0b0c0d0e0f",
            || {
                b1.wait();
                Some(1u32)
            },
            || None,
            || Found::Absent,
            |_| None,
        )
    });
    let d2 = Arc::clone(&domain);
    let b2 = Arc::clone(&barrier);
    let t2 = std::thread::spawn(move || {
        try_load_existing_in_domain(
            &d2,
            &id_b,
            "aa0f0e0d0c0b0a090807060504030201",
            || {
                b2.wait();
                Some(2u32)
            },
            || None,
            || Found::Absent,
            |_| None,
        )
    });

    let r1 = t1.join().expect("thread 1 completed without deadlock");
    let r2 = t2.join().expect("thread 2 completed without deadlock");
    assert_eq!(r1.expect("primary hit A").0, 1);
    assert_eq!(r2.expect("primary hit B").0, 2);
}

#[test]
fn periodic_flush_defers_small_rolling_batches_until_threshold_or_interval() {
    let domain = Domain::new("graphics", "graphics.plib", None, true, None);
    assert!(!domain.periodic_flush_due(1_000));

    // A few rolling-upgraded stores must NOT trigger a 500MB .plib flush every 20s.
    for i in 0u16..10 {
        let mut id = [0u8; 16];
        id[..2].copy_from_slice(&i.to_le_bytes());
        domain.record_stored(id);
    }
    assert!(domain.is_dirty());
    // First check arms the interval clock without flushing immediately.
    assert!(!domain.periodic_flush_due(20_000));
    assert!(!domain.periodic_flush_due(40_000));
    assert!(!domain.periodic_flush_due(20_000 + PERIODIC_FLUSH_MAX_INTERVAL_MS - 1));
    // Once max interval elapses, periodic flush becomes due.
    assert!(domain.periodic_flush_due(20_000 + PERIODIC_FLUSH_MAX_INTERVAL_MS));

    // Reaching PERIODIC_FLUSH_MIN_STORES also triggers periodic flush immediately.
    let domain2 = Domain::new("graphics", "graphics.plib", None, true, None);
    for i in 0..PERIODIC_FLUSH_MIN_STORES {
        let mut id = [0u8; 16];
        id[..8].copy_from_slice(&i.to_le_bytes());
        domain2.record_stored(id);
    }
    assert!(domain2.periodic_flush_due(1_000));
}

#[test]
fn streaming_library_write_is_byte_identical_to_encode_library() {
    let blob: Vec<u8> = (0..4099).map(|i| (i * 31) as u8).collect();
    let stored = [[0x02; 16], [0x01; 16], [0x02; 16], [0xFF; 16]];
    let warm = [[0x10; 16], [0x05; 16]];
    let stamp = Some([0x77; 32]);

    let expected = encode_library(&blob, &stored, &warm, stamp);
    let mut streamed = Vec::new();
    let written = write_library_streaming(&mut streamed, &blob, &stored, &warm, stamp)
        .expect("streaming write");
    assert_eq!(written, expected.len());
    assert_eq!(streamed, expected);
}

#[test]
fn large_library_defers_periodic_flush_until_large_batch_or_long_interval() {
    assert_eq!(
        effective_periodic_flush_thresholds(LARGE_LIBRARY_STORED_THRESHOLD - 1),
        (PERIODIC_FLUSH_MIN_STORES, PERIODIC_FLUSH_MAX_INTERVAL_MS)
    );
    assert_eq!(
        effective_periodic_flush_thresholds(LARGE_LIBRARY_STORED_THRESHOLD),
        (
            LARGE_LIBRARY_FLUSH_MIN_STORES,
            LARGE_LIBRARY_FLUSH_MAX_INTERVAL_MS
        )
    );

    let domain = Domain::new("graphics", "graphics.plib", None, true, None);
    domain
        .stored_count
        .store(LARGE_LIBRARY_STORED_THRESHOLD + 10_000, Ordering::Release);
    for i in 0..PERIODIC_FLUSH_MIN_STORES {
        let mut id = [0u8; 16];
        id[..8].copy_from_slice(&i.to_le_bytes());
        domain.record_stored(id);
    }
    // Restore large pre-existing count (record_stored overwrote with HashSet len).
    domain
        .stored_count
        .store(LARGE_LIBRARY_STORED_THRESHOLD + 10_000, Ordering::Release);
    assert!(!domain.periodic_flush_due(20_000));
    assert!(!domain.periodic_flush_due(20_000 + PERIODIC_FLUSH_MAX_INTERVAL_MS));
    assert!(domain.periodic_flush_due(20_000 + LARGE_LIBRARY_FLUSH_MAX_INTERVAL_MS));

    let domain2 = Domain::new("compute", "compute.plib", None, false, None);
    domain2.dirty.store(true, Ordering::Release);
    domain2
        .stored_count
        .store(LARGE_LIBRARY_STORED_THRESHOLD, Ordering::Release);
    domain2
        .dirty_stores
        .store(LARGE_LIBRARY_FLUSH_MIN_STORES - 1, Ordering::Release);
    assert!(!domain2.periodic_flush_due(1_000));
    domain2
        .dirty_stores
        .store(LARGE_LIBRARY_FLUSH_MIN_STORES, Ordering::Release);
    assert!(domain2.periodic_flush_due(1_000));
}

#[test]
fn periodic_flush_checks_each_domain_independently() {
    let backend = LibraryBackend::new(None, None);
    backend.compute.dirty.store(true, Ordering::Release);
    backend
        .compute
        .dirty_stores
        .store(PERIODIC_FLUSH_MIN_STORES, Ordering::Release);
    backend.graphics.dirty.store(true, Ordering::Release);
    backend
        .graphics
        .stored_count
        .store(LARGE_LIBRARY_STORED_THRESHOLD + 50_000, Ordering::Release);
    backend.graphics.dirty_stores.store(1, Ordering::Release);

    assert!(backend.any_periodic_flush_due(10_000));
    assert!(backend.compute.periodic_flush_due(10_000));
    assert!(!backend.graphics.periodic_flush_due(10_000));
}

#[test]
fn a_recycled_slot_lets_go_of_what_only_the_old_library_held() {
    use std::sync::Weak;

    // A model of a native pipeline library: it holds every PSO stored into it
    // or loaded from it until the library itself goes.
    struct Library {
        held: Mutex<Vec<Arc<String>>>,
    }
    impl Library {
        fn load(&self, pso: &Arc<String>) -> Arc<String> {
            self.held.lock().unwrap().push(Arc::clone(pso));
            Arc::clone(pso)
        }
    }

    let slot: LiveSlot<Library> = LiveSlot::new();
    assert!(!slot.opened());
    assert!(slot.current().is_none());
    let lib = slot
        .get_or_open(|| {
            Some(Library {
                held: Mutex::new(Vec::new()),
            })
        })
        .unwrap();
    assert!(slot.opened());

    // The old-generation PSO a rolling upgrade served first, loaded from the library.
    let old_gen: Arc<String> = Arc::new("old-gen".to_owned());
    let weak_old: Weak<String> = Arc::downgrade(&old_gen);
    let made = lib.load(&old_gen);
    drop(old_gen);
    drop(lib);

    // The upgrade swaps the pipeline's PSO: the layer lets go of the old one...
    let in_flight = Arc::clone(&made); // a recorded list's own hold
    drop(made);
    // ...but the library still holds it: nothing on the card is freed.
    assert!(weak_old.upgrade().is_some());

    // A caller in the middle of a load holds the old library across the recycle.
    let caller = slot.current().unwrap();
    let old = slot
        .replace(Library {
            held: Mutex::new(Vec::new()),
        })
        .unwrap();
    assert!(Arc::ptr_eq(&old, &caller));
    assert!(!Arc::ptr_eq(&slot.current().unwrap(), &caller));
    drop(old);
    assert!(
        weak_old.upgrade().is_some(),
        "the caller's library still holds it"
    );
    drop(caller);
    assert!(
        weak_old.upgrade().is_some(),
        "the recorded list still names it"
    );
    drop(in_flight);
    assert!(weak_old.upgrade().is_none(), "let go once nothing names it");

    // A failed open stays closed, and a closed slot is never replaced.
    let closed: LiveSlot<Library> = LiveSlot::new();
    assert!(closed.get_or_open(|| None).is_none());
    assert!(closed.opened());
    assert!(closed.get_or_open(|| panic!("opened once")).is_none());
    assert!(
        closed
            .replace(Library {
                held: Mutex::new(Vec::new())
            })
            .is_none()
    );

    // `take` empties an open slot (the domain's drop).
    assert!(slot.take().is_some());
    assert!(!slot.opened());
}

#[test]
fn recycles_follow_let_go_pipelines_and_come_sooner_under_pressure() {
    // Nothing let go: never.
    assert!(!recycle_due(0, u64::MAX, true, true));
    // The ordinary course: a batch of let-go PSOs, and a minute between recycles.
    assert!(!recycle_due(RECYCLE_MIN_LET_GO - 1, u64::MAX, false, false));
    assert!(recycle_due(RECYCLE_MIN_LET_GO, u64::MAX, false, false));
    assert!(!recycle_due(
        RECYCLE_MIN_LET_GO,
        RECYCLE_MIN_INTERVAL_MS - 1,
        false,
        false
    ));
    assert!(recycle_due(
        RECYCLE_MIN_LET_GO,
        RECYCLE_MIN_INTERVAL_MS,
        false,
        false
    ));
    // The card short of memory, or a rolling upgrade's end: fewer and sooner.
    for (pressure, urgent) in [(true, false), (false, true)] {
        assert!(!recycle_due(
            RECYCLE_PRESSURE_MIN_LET_GO - 1,
            u64::MAX,
            pressure,
            urgent
        ));
        assert!(recycle_due(
            RECYCLE_PRESSURE_MIN_LET_GO,
            RECYCLE_PRESSURE_INTERVAL_MS,
            pressure,
            urgent
        ));
        assert!(!recycle_due(
            RECYCLE_PRESSURE_MIN_LET_GO,
            RECYCLE_PRESSURE_INTERVAL_MS - 1,
            pressure,
            urgent
        ));
    }
    // A 6,312-pipeline rolling upgrade asks for a handful of recycles, not thousands.
    const { assert!(RECYCLE_MIN_LET_GO >= 512 && RECYCLE_PRESSURE_INTERVAL_MS >= 10_000) };
}

#[test]
fn a_long_rolling_upgrade_keeps_the_psos_the_library_holds_bounded() {
    // The host's once-a-second sweep (`recycle_soon(false)`) over a session
    // as long as 2026-12-10's (9,548 s, 20,800 drawn pipelines upgraded,
    // each upgrade letting go of one PSO), plus evictions: 4 let go a second.
    for pressure in [false, true] {
        let mut let_go = 0u64;
        let mut last_ms = 0u64;
        let mut most = 0u64;
        let mut recycles = 0u64;
        let mut total = 0u64;
        for second in 1..=9_600u64 {
            let now_ms = second * 1_000;
            let_go += 4;
            total += 4;
            most = most.max(let_go);
            let since = if last_ms == 0 {
                u64::MAX
            } else {
                now_ms - last_ms
            };
            if recycle_due(let_go, since, pressure, false) {
                let_go = 0;
                last_ms = now_ms;
                recycles += 1;
            }
        }
        let interval_s = if pressure {
            RECYCLE_PRESSURE_INTERVAL_MS
        } else {
            RECYCLE_MIN_INTERVAL_MS
        } / 1_000;
        let floor = if pressure {
            RECYCLE_PRESSURE_MIN_LET_GO
        } else {
            RECYCLE_MIN_LET_GO
        };
        let bound = floor.max(4 * interval_s) + 4;
        assert!(
            most <= bound,
            "pressure={pressure}: {most} PSOs held past the bound {bound}"
        );
        assert!(let_go <= bound);
        assert!(
            recycles >= total / bound,
            "pressure={pressure}: {recycles} recycles for {total} let go"
        );
        assert!(
            recycles <= 9_600 / interval_s,
            "pressure={pressure}: {recycles} recycles"
        );
    }
}

/// A COM object whose last release is seen: given to a PSO as private
/// data, it goes when the runtime destroys the PSO.
#[repr(C)]
struct Sentinel {
    methods: &'static SentinelMethods,
    refs: AtomicUsize,
    gone: Arc<std::sync::atomic::AtomicBool>,
}

#[repr(C)]
struct SentinelMethods {
    query: unsafe extern "system" fn(
        *mut std::ffi::c_void,
        *const windows::core::GUID,
        *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

static SENTINEL_METHODS: SentinelMethods = SentinelMethods {
    query: sentinel_query,
    add_ref: sentinel_add_ref,
    release: sentinel_release,
};

unsafe extern "system" fn sentinel_query(
    this: *mut std::ffi::c_void,
    iid: *const windows::core::GUID,
    out: *mut *mut std::ffi::c_void,
) -> windows::core::HRESULT {
    // SAFETY: COM contract: `out` and `iid` are valid pointers.
    unsafe {
        if *iid == windows::core::IUnknown::IID {
            sentinel_add_ref(this);
            *out = this;
            windows::core::HRESULT(0)
        } else {
            *out = std::ptr::null_mut();
            windows::Win32::Foundation::E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn sentinel_add_ref(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: `this` is a live `Sentinel`.
    let s = unsafe { &*this.cast::<Sentinel>() };
    s.refs.fetch_add(1, Ordering::AcqRel) as u32 + 1
}

unsafe extern "system" fn sentinel_release(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: `this` is a live `Sentinel` made by `Box::into_raw`.
    let left = unsafe { &*this.cast::<Sentinel>() }
        .refs
        .fetch_sub(1, Ordering::AcqRel)
        - 1;
    if left == 0 {
        // SAFETY: the last reference: made by `Box::into_raw`.
        let s = unsafe { Box::from_raw(this.cast::<Sentinel>()) };
        s.gone.store(true, Ordering::Release);
    }
    left as u32
}

#[test]
#[ignore = "requires a native Windows D3D12 hardware adapter with persistent identity"]
fn native_library_holds_a_let_go_pso_until_it_is_recycled() {
    let (device, identity) = select_high_perf_hardware_device();
    let root = host::root_signature_from_params(
        &device,
        &[host::root_param_descriptor(
            D3D12_ROOT_PARAMETER_TYPE_UAV,
            0,
        )],
    )
    .unwrap();
    let cs_code = host::compile(CS_SOURCE, s!("main"), s!("cs_5_1")).unwrap();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: `root` outlives `desc`; `ManuallyDrop` never releases it.
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: cs_code.as_ptr().cast(),
            BytecodeLength: cs_code.len(),
        },
        ..Default::default()
    };
    let name = blob_name("compute", b"u0", &[&cs_code], "recycle");
    let id = parse_hex_key_16(&name).unwrap();
    let scratch = Scratch::new("hw-recycle");
    let backend = LibraryBackend::new(
        Some(blobs::native_windows_dir(&scratch.0, identity)),
        Some(None),
    );

    let out = execute_with_library(
        &backend,
        id,
        &name,
        "compute",
        &LibraryLoad::Compute(&device, &desc),
        false,
        None,
        || Found::Absent,
        // SAFETY: `desc` references a live root signature and bytecode.
        |_| unsafe { device.CreateComputePipelineState(&desc) },
    )
    .unwrap();
    let LibraryOutcome::Compiled { pso, .. } = out else {
        panic!("expected a cold compile")
    };
    let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sentinel = Box::into_raw(Box::new(Sentinel {
        methods: &SENTINEL_METHODS,
        refs: AtomicUsize::new(1),
        gone: Arc::clone(&gone),
    }));
    const KEY: windows::core::GUID =
        windows::core::GUID::from_u128(0x0c1e_5a7d_2b9f_4e61_a3d4_7f80_91b2_c3d4);
    // SAFETY: a COM object of ours; the `IUnknown` owns the reference it was made with.
    let unknown = unsafe { windows::core::IUnknown::from_raw(sentinel.cast()) };
    // SAFETY: a plain call on a live PSO; the runtime takes its own reference.
    unsafe { pso.SetPrivateDataInterface(&KEY, &unknown) }.unwrap();
    drop(unknown);

    // The layer lets go of its last public reference: the library still holds it.
    drop(pso);
    assert!(
        !gone.load(Ordering::Acquire),
        "the library holds a stored PSO past its last public release"
    );

    backend.compute.recycle_asked.store(true, Ordering::Release);
    backend.compute.flush();
    assert!(!backend.compute.recycle_asked.load(Ordering::Acquire));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !gone.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        gone.load(Ordering::Acquire),
        "a recycle lets go of the PSO only the old library held"
    );

    // The recycled library still has it: loaded with no compile.
    let again = try_load_existing_only(
        &backend,
        id,
        &name,
        "compute",
        &LibraryLoad::Compute(&device, &desc),
        || Found::Absent,
        |_| panic!("no compile after a recycle"),
    );
    assert!(again.is_some());
}

#[test]
fn flush_quiet_window_parses_and_waits_for_no_submission() {
    assert_eq!(parse_flush_quiet_ms(None), DEFAULT_FLUSH_QUIET_MS);
    assert_eq!(parse_flush_quiet_ms(Some("junk")), DEFAULT_FLUSH_QUIET_MS);
    assert_eq!(parse_flush_quiet_ms(Some("0")), 0);
    assert_eq!(parse_flush_quiet_ms(Some(" 250 ")), 250);
    assert_eq!(parse_flush_quiet_ms(Some("999999999")), 60_000);

    // No submission yet (boot, preload): quiet.
    assert!(quiet_at(10, 0, DEFAULT_FLUSH_QUIET_MS));
    // Gameplay submitting every frame: never quiet.
    assert!(!quiet_at(100_000, 100_000 - 16, DEFAULT_FLUSH_QUIET_MS));
    assert!(!quiet_at(
        100_000,
        100_000 - (DEFAULT_FLUSH_QUIET_MS - 1),
        DEFAULT_FLUSH_QUIET_MS
    ));
    // The title stopped submitting long enough (load, pause, alt-tab, minimize).
    assert!(quiet_at(
        100_000,
        100_000 - DEFAULT_FLUSH_QUIET_MS,
        DEFAULT_FLUSH_QUIET_MS
    ));
    // 0 restores flushing whenever asked.
    assert!(quiet_at(100_000, 100_000, 0));
    // A clock read just before the submission was noted never wraps into "quiet".
    assert!(!quiet_at(99_999, 100_000, DEFAULT_FLUSH_QUIET_MS));
}

#[test]
fn flush_during_gameplay_is_deferred_and_leaves_everything_asked() {
    let scratch = Scratch::new("quiet-defer");
    let domain = Domain::new(
        "graphics",
        GRAPHICS_FILE,
        Some(scratch.0.clone()),
        true,
        Some(None),
    );
    domain.record_stored([0x11; 16]);
    domain.recycle_asked.store(true, Ordering::Release);
    let stores_before = domain.dirty_stores.load(Ordering::Acquire);

    let asked = AtomicUsize::new(0);
    let outcome = domain.flush_when(|| {
        asked.fetch_add(1, Ordering::Relaxed);
        false
    });
    assert_eq!(outcome, FlushOutcome::Deferred);
    assert_eq!(asked.load(Ordering::Relaxed), 1);
    // Nothing was taken: the flush and the recycle stay asked for the next quiet window.
    assert!(domain.is_dirty());
    assert!(domain.recycle_asked.load(Ordering::Acquire));
    assert_eq!(domain.dirty_stores.load(Ordering::Acquire), stores_before);
    assert!(!scratch.0.join(GRAPHICS_FILE).exists());
    // The library is never taken exclusively while deferring.
    assert!(domain.serialize_gate.try_write().is_ok());

    // Nothing to do: never asks about gameplay at all.
    let idle = Domain::new(
        "compute",
        COMPUTE_FILE,
        Some(scratch.0.clone()),
        false,
        Some(None),
    );
    assert_eq!(
        idle.flush_when(|| panic!("an idle library never waits for quiet")),
        FlushOutcome::Done
    );
}

/// A pipeline state of no device: a [`Sentinel`] seen through
/// `ID3D12PipelineState` (only its `IUnknown` part is ever called here).
fn sentinel_pso() -> (ID3D12PipelineState, Arc<std::sync::atomic::AtomicBool>) {
    let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sentinel = Box::into_raw(Box::new(Sentinel {
        methods: &SENTINEL_METHODS,
        refs: AtomicUsize::new(1),
        gone: Arc::clone(&gone),
    }));
    // SAFETY: a COM object of ours that owns the reference it was made with;
    // nothing here calls past its `IUnknown` methods.
    (
        unsafe { ID3D12PipelineState::from_raw(sentinel.cast()) },
        gone,
    )
}

#[test]
fn store_never_waits_for_a_flush_holding_the_library() {
    use std::sync::mpsc;
    use std::time::Duration;

    let domain = Arc::new(Domain::new(
        "graphics",
        GRAPHICS_FILE,
        None,
        true,
        Some(None),
    ));
    let (pso, gone) = sentinel_pso();
    let id = [0x5A; 16];
    let name_w = hex_utf16(&id);

    // A flush holds the library exclusively (`Serialize()`, a recycle's remake).
    let gate = domain.serialize_gate.write().unwrap();

    // The title's thread just made a pipeline for its draw and stores it:
    // it must come back at once, not after the flush.
    let (tx, rx) = mpsc::channel();
    let d = Arc::clone(&domain);
    let worker_pso = pso.clone();
    let worker = std::thread::spawn(move || {
        let began = std::time::Instant::now();
        store_pipeline(&id, &name_w, &worker_pso, &d, Some([0x77; 16]));
        tx.send(began.elapsed()).unwrap();
    });
    let took = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("store_pipeline blocked behind a flush holding serialize_gate");
    worker.join().unwrap();
    assert!(
        took < Duration::from_millis(500),
        "store waited {took:?} for the flush"
    );
    assert_eq!(
        domain.deferred_len(),
        1,
        "the store is deferred, not dropped"
    );
    assert!(domain.has_deferred.load(Ordering::Acquire));

    // While the flush still holds the library, a drain does not wait either.
    domain.apply_deferred_stores();
    assert_eq!(domain.deferred_len(), 1);

    // The flush lets go: the deferred store is made (here: no live library,
    // so it is let go) and its reference released.
    drop(gate);
    domain.apply_deferred_stores();
    assert_eq!(domain.deferred_len(), 0);
    assert!(!domain.has_deferred.load(Ordering::Acquire));
    drop(pso);
    assert!(
        gone.load(Ordering::Acquire),
        "the deferred store held its PSO no longer than needed"
    );
}

#[test]
fn many_stores_and_loads_race_a_held_library_without_blocking() {
    use std::sync::Barrier;
    use std::sync::mpsc;
    use std::time::Duration;

    const THREADS: usize = 8;
    const PER: usize = 64;
    let domain = Arc::new(Domain::new(
        "graphics",
        GRAPHICS_FILE,
        None,
        true,
        Some(None),
    ));
    let (pso, _gone) = sentinel_pso();
    let stored_id = [0x01; 16];
    domain.record_stored(stored_id);

    let gate = domain.serialize_gate.write().unwrap();
    let barrier = Arc::new(Barrier::new(THREADS));
    let (tx, rx) = mpsc::channel();
    for t in 0..THREADS {
        let d = Arc::clone(&domain);
        let b = Arc::clone(&barrier);
        let tx = tx.clone();
        let p = pso.clone();
        std::thread::spawn(move || {
            b.wait();
            for i in 0..PER {
                let mut id = [0u8; 16];
                id[0] = (i % 4) as u8;
                id[1] = t as u8;
                id[2] = i as u8;
                store_pipeline(&id, &hex_utf16(&id), &p, &d, None);
                let hit = try_load_existing_in_domain(
                    &d,
                    &stored_id,
                    "01010101010101010101010101010101",
                    || Some(()),
                    || None,
                    || Found::Absent,
                    |_| None,
                );
                assert!(hit.is_some());
            }
            tx.send(()).unwrap();
        });
    }
    drop(tx);
    for _ in 0..THREADS {
        rx.recv_timeout(Duration::from_secs(10))
            .expect("a lookup or store blocked behind a flush holding the library");
    }
    assert_eq!(domain.deferred_len(), THREADS * PER);
    drop(gate);
    domain.apply_deferred_stores();
    assert_eq!(domain.deferred_len(), 0);
}
