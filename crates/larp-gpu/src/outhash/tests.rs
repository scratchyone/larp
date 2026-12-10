use super::pure::*;

/// Bytes of a synthetic picture: `w` x `h` texels of `bpe` bytes, rows
/// `pitch` apart, padding filled with `pad`.
fn picture(w: u32, h: u32, bpe: u32, pitch: u32, pad: u8, seed: u32) -> Vec<u8> {
    let mut out = vec![pad; (pitch * h) as usize];
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    for r in 0..h {
        for c in 0..w * bpe {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            out[(r * pitch + c) as usize] = x as u8;
        }
    }
    out
}

#[test]
fn outhash_tiles_of_a_1920x1088_rgba8_target() {
    let l = Layout::texture(1920 * 4, 1920 * 4, 1088, 1920);
    assert_eq!((l.tiles_x(), l.tiles_y(), l.tile_cols), (30, 17, 256));
    let bc = Layout::texture(512 * 16 / 4 * 4, 128 * 16, 128, 128);
    assert_eq!(bc.tile_cols, 64 * 16);
    let b = Layout::buffer(200_000);
    assert_eq!((b.tiles_x(), b.tiles_y(), b.total), (1, 4, 200_000));
}

#[test]
fn outhash_same_bytes_same_hash_whatever_the_pitch_and_padding() {
    let (w, h, bpe) = (100, 70, 4);
    let a = picture(w, h, bpe, 512, 0x00, 7);
    let b = picture(w, h, bpe, 768, 0xEE, 7);
    let la = Layout::texture(512, w * bpe, h, w);
    let lb = Layout::texture(768, w * bpe, h, w);
    assert_eq!(tile_hashes(&a, &la), tile_hashes(&b, &lb));
    assert_eq!(fold(&[(la.total, la.tiles_x(), &tile_hashes(&a, &la))]), fold(&[(lb.total, lb.tiles_x(), &tile_hashes(&b, &lb))]));
}

#[test]
fn outhash_one_bit_changes_its_tile_only_and_the_fold() {
    let (w, h, bpe, pitch) = (130, 130, 4, 768);
    let l = Layout::texture(pitch, w * bpe, h, w);
    let a = picture(w, h, bpe, pitch, 0, 3);
    let ta = tile_hashes(&a, &l);
    for (r, c) in [(0u32, 0u32), (65, 300), (129, w * bpe - 1)] {
        let mut b = a.clone();
        b[(r * pitch + c) as usize] ^= 1;
        let tb = tile_hashes(&b, &l);
        let tile = (r / 64 * l.tiles_x() + c / l.tile_cols) as usize;
        for k in 0..ta.len() {
            assert_eq!(ta[k] == tb[k], k != tile, "byte ({r},{c}) tile {k}");
        }
        assert_ne!(fold(&[(l.total, l.tiles_x(), &ta)]), fold(&[(l.total, l.tiles_x(), &tb)]));
    }
}

#[test]
fn outhash_swapped_words_change_the_hash() {
    let l = Layout::buffer(64);
    let mut a = vec![0u8; 64];
    a[0..4].copy_from_slice(&1u32.to_le_bytes());
    a[4..8].copy_from_slice(&2u32.to_le_bytes());
    let mut b = a.clone();
    b[0..4].copy_from_slice(&2u32.to_le_bytes());
    b[4..8].copy_from_slice(&1u32.to_le_bytes());
    assert_ne!(tile_hashes(&a, &l), tile_hashes(&b, &l));
}

#[test]
fn outhash_bytes_past_the_range_are_not_hashed() {
    // 10 bytes of a buffer: the copy's bytes past them are whatever.
    let l = Layout::buffer(10);
    let mut a = vec![0x5Au8; 2048];
    let mut b = a.clone();
    a[10..].fill(0);
    b[10..].fill(0xFF);
    assert_eq!(tile_hashes(&a, &l), tile_hashes(&b, &l));
    b[9] ^= 0x80;
    assert_ne!(tile_hashes(&a, &l), tile_hashes(&b, &l));
    // A row of 6 bytes (R16G16B16 of one texel... any odd width): the pad
    // after it is not hashed.
    let t = Layout::texture(256, 6, 2, 1);
    let mut c = vec![0u8; 512];
    let mut d = c.clone();
    d[6] = 9;
    d[256 + 7] = 9;
    assert_eq!(tile_hashes(&c, &t), tile_hashes(&d, &t));
    c[5] = 1;
    assert_ne!(tile_hashes(&c, &t), tile_hashes(&d, &t));
}

#[test]
fn outhash_fold_tells_shapes_and_parts_apart() {
    let a = [[1u32, 2, 3, 4]];
    let b = [[5u32, 6, 7, 8]];
    let ab = fold(&[(16, 1, &a), (16, 1, &b)]);
    let ba = fold(&[(16, 1, &b), (16, 1, &a)]);
    assert_ne!(ab, ba);
    assert_ne!(fold(&[(16, 1, &a)]), fold(&[(20, 1, &a)]));
    assert_eq!(hex(ab).len(), 32);
}

#[test]
fn outhash_room_takes_aligned_and_joins_what_is_given_back() {
    let mut r = Room::new(4096);
    let a = r.take(100, 512).unwrap();
    let b = r.take(600, 512).unwrap();
    let c = r.take(10, 512).unwrap();
    assert_eq!((a, b, c), (0, 512, 1536));
    assert!(r.take(4096, 512).is_none());
    r.give(b, 600);
    assert_eq!(r.take(600, 512), Some(512));
    r.give(512, 600);
    r.give(a, 100);
    r.give(c, 10);
    assert_eq!(r.free_units(), 4096);
    assert_eq!(r.take(4096, 512), Some(0));
}

#[test]
fn outhash_pass_keeps_each_write_by_its_last_draw_until_the_targets_change() {
    let mut p = Pass::default();
    let t: &[usize] = &[0x100, 0x200];
    let ds = Some(0x300);
    let w = |l, i, k, what| Writer { what, l, i, k };
    assert!(p.before("draw", Some((t, ds))).is_empty());
    p.drew(vec![w(1, 0, 0, Written::Texture(0x100)), w(1, 0, 1, Written::Texture(0x300))]);
    assert!(p.before("barrier", None).is_empty());
    assert!(p.before("draw_indexed", Some((t, ds))).is_empty());
    p.drew(vec![w(1, 2, 0, Written::Texture(0x100)), w(1, 2, 2, Written::Span(16, 32))]);
    // Another set of targets ends the pass.
    let ended = p.before("draw", Some((&[0x400], None)));
    assert_eq!(
        ended,
        vec![w(1, 0, 1, Written::Texture(0x300)), w(1, 2, 0, Written::Texture(0x100)), w(1, 2, 2, Written::Span(16, 32))]
    );
    p.drew(vec![w(1, 3, 0, Written::Texture(0x400))]);
    // A dispatch ends it; then nothing is open.
    assert_eq!(p.before("dispatch", None), vec![w(1, 3, 0, Written::Texture(0x400))]);
    assert!(p.end().is_empty());
}

#[test]
fn outhash_writers_mark_the_textures_of_w() {
    let ws = writers(7, 3, &[(0, 16), (100, 200)], &[(0xABC, 1)]);
    assert_eq!(ws[0].what, Written::Span(0, 16));
    assert_eq!(ws[1].what, Written::Texture(0xABC));
    assert_eq!((ws[1].l, ws[1].i, ws[1].k), (7, 3, 1));
}

#[test]
fn outhash_fields_are_the_tape_shape() {
    let h = [0x0123_4567, 0x89ab_cdef, 0, 0xffff_ffff];
    let text = fields_text(
        At::PassEnd,
        &[
            Outcome::Hashed { k: 0, hash: h, sub: None, tiles: Some((64, vec![h])) },
            Outcome::Hashed { k: 1, hash: h, sub: Some((2, 3)), tiles: None },
            Outcome::Cut { k: 2 },
        ],
    )
    .unwrap();
    assert_eq!(
        text,
        ",\"oh\":[[0,\"0123456789abcdef00000000ffffffff\"],[1,\"0123456789abcdef00000000ffffffff\",[2,3]]],\
         \"oht\":[[0,64,[\"0123456789abcdef00000000ffffffff\"]]],\"oh_at\":\"pass_end\",\"oh_cut\":[2]"
    );
    assert_eq!(fields_text(At::Cmd, &[]), None);
    assert_eq!(fields_text(At::Cmd, &[Outcome::Cut { k: 0 }]).unwrap(), ",\"oh_at\":\"cmd\",\"oh_cut\":[0]");
}

#[test]
fn outhash_barrier_ranges_hold_the_right_subresources() {
    // 3 mips, 2 slices, 2 planes: index = mip + slice * 3 + plane * 6.
    assert!(sub_holds([u32::MAX, 0, 0, 0, 0, 0], 7, 3, 2));
    assert!(sub_holds([4, 0, 0, 0, 0, 0], 4, 3, 2));
    assert!(!sub_holds([4, 0, 0, 0, 0, 0], 5, 3, 2));
    // Mips 1..3 of slice 1, plane 0.
    let r = [1, 2, 1, 1, 0, 1];
    assert!(sub_holds(r, 1 + 3, 3, 2));
    assert!(sub_holds(r, 2 + 3, 3, 2));
    assert!(!sub_holds(r, 3, 3, 2));
    assert!(!sub_holds(r, 1 + 3 + 6, 3, 2));
}

#[test]
fn outhash_shader_compiles() {
    let code = super::compile().expect("the hash pass compiles");
    assert!(!code.is_empty());
}

/// The card's tile hashes are the reference's, bit for bit.
#[test]
#[ignore = "requires a D3D12 device"]
fn outhash_shader_matches_the_reference_on_hardware() {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.expect("D3D12CreateDevice");
    let device = device.unwrap();
    let (root, pso) = super::make_pipeline(&device).expect("pipeline");
    let shared = |bytes: u64| -> (ID3D12Resource, *mut u8) {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut b: Option<ID3D12Resource> = None;
        let mut p = std::ptr::null_mut();
        // SAFETY: plain creation and mapping.
        unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b).unwrap();
            let b = b.unwrap();
            b.Map(0, None, Some(&mut p)).unwrap();
            (b, p.cast())
        }
    };
    // A picture of odd width and padded rows, and an odd-length buffer.
    let (w, h, bpe, pitch) = (333u32, 150u32, 4u32, 1536u32);
    let pic = picture(w, h, bpe, pitch, 0xCD, 11);
    let lp = Layout::texture(pitch, w * bpe, h, w);
    let buf: Vec<u8> = (0..200_003u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let lb = Layout::buffer(buf.len() as u32);
    let cases = [(pic, lp), (buf, lb)];
    let mut made = Vec::new();
    for (bytes, l) in &cases {
        let (src, sp) = shared((bytes.len() as u64 + 4096).next_multiple_of(256));
        let (dst, dp) = shared(u64::from(l.tiles()) * 16);
        // SAFETY: inside the mapped buffers.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), sp, bytes.len()) };
        made.push((src, dst, dp));
    }
    // SAFETY: plain queue, list and fence use on live objects.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        for ((_, l), (src, dst, _)) in cases.iter().zip(&made) {
            let k = l.constants();
            list.SetComputeRoot32BitConstants(0, 6, k.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, src.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, dst.GetGPUVirtualAddress());
            list.Dispatch(l.tiles_x(), l.tiles_y(), 1);
        }
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        WaitForSingleObject(event, INFINITE);
        let _ = CloseHandle(event);
        for ((bytes, l), (_, _, dp)) in cases.iter().zip(&made) {
            let got: Vec<[u32; 4]> = (0..l.tiles() as usize).map(|t| std::ptr::read_volatile(dp.cast::<[u32; 4]>().add(t))).collect();
            assert_eq!(got, tile_hashes(bytes, l));
        }
    }
}
