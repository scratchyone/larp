//! The bridge's routing with a stand-in backend, and, where a Vulkan device
//! is present (a card, or lavapipe on a build box), real pipelines, the sparse
//! window, and timeline-ordered dispatches of a translated console program.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use larp_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use larp_spirv::Spirv;

use super::*;
use crate::qualify::tests::caps;
use crate::window::Backing;

/// Tests that read process-wide state (the handle counts, the host wave).
pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

// ---- console programs ------------------------------------------------------

const S_ENDPGM: u32 = 0xBF81_0000;

fn s_load_dwordx4(sdata: u32, sbase: u32) -> [u32; 2] {
    [0xF400_0000 | 2 << 18 | sdata << 6 | sbase >> 1, 0xFA00_0000]
}

fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

fn mubuf(op: u32, vdata: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
    [
        0xE000_0000 | op << 18 | 1 << 12,
        0x80 << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr,
    ]
}

fn program(body: &[u32]) -> NativeProgram {
    let mut words = body.to_vec();
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            // Four user SGPRs, the group id X, thread ids in v0.
            rsrc2: 4 << 1 | 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Reads the buffer descriptor at the title address in s[0:1], adds 1.0 to
/// the lane's float and stores it back.
fn add_one() -> Spirv {
    let mut body = s_load_dwordx4(8, 0).to_vec();
    body.push(vop2(0x1A, 1, 0x82, 0)); // v_lshlrev_b32 v1, 2, v0
    body.extend(mubuf(0x0C, 2, 1, 8)); // buffer_load_dword v2, v1, s[8:11] offen
    body.push(vop2(0x03, 2, 0xF2, 2)); // v_add_f32 v2, 1.0, v2 (VOP2's vsrc1 is a VGPR number)
    body.extend(mubuf(0x1C, 2, 1, 8)); // buffer_store_dword v2, v1, s[8:11] offen
    larp_shader::emit::set_host_max_wave(32);
    larp_spirv::compute_program(&program(&body)).expect("translates")
}

/// A raw (stride 0) GFX10 buffer descriptor over `bytes` bytes at title address `base`.
fn vsharp(base: u64, bytes: u32) -> [u32; 4] {
    [base as u32, (base >> 32) as u32 & 0xFFFF, bytes, 0]
}

// ---- a stand-in backend ----------------------------------------------------

struct Fake {
    caps: DeviceCaps,
    made: AtomicUsize,
    fail: bool,
}

impl Fake {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            caps: caps(),
            made: AtomicUsize::new(0),
            fail: false,
        })
    }
}

impl Backend for Fake {
    type Pipeline = usize;

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn make_pipeline(&self, _: &Spirv, _: &Requirements) -> Result<usize, String> {
        if self.fail {
            return Err("VK_ERROR_UNKNOWN".into());
        }
        Ok(self.made.fetch_add(1, Ordering::Relaxed))
    }
}

const TITLE: u64 = 0x80_0000_0000;
const G: u64 = 64 * 1024;

#[test]
fn a_program_is_made_once_and_routes_only_inside_the_window() {
    let _s = serial();
    let fake = Fake::new();
    let bridge = Bridge::new(Arc::clone(&fake), Policy::default(), 32, false);
    let id = ProgramId([7; 32]);
    let s = add_one();
    assert!(matches!(bridge.prepare_spirv(id, &s), Route::Vulkan(_)));
    assert_eq!(fake.made.load(Ordering::Relaxed), 1);
    let touched = [Range::new(TITLE + 16, 256)];
    // No window yet, then a window with nothing bound where the dispatch reaches.
    assert_eq!(
        bridge.route(id, Some(&touched)).fallback(),
        Some(&Fallback::NotInWindow)
    );
    let mut w = VaWindow::new(TITLE, 16 * G, 0x7000_0000_0000, G).unwrap();
    bridge.set_window(Some(w.clone()));
    assert_eq!(
        bridge.route(id, Some(&touched)).fallback(),
        Some(&Fallback::NotInWindow)
    );
    w.bind(
        Range::new(TITLE, G),
        Backing {
            memory: 1,
            offset: 0,
        },
    )
    .unwrap();
    bridge.set_window(Some(w.clone()));
    match bridge.route(id, Some(&touched)) {
        Route::Vulkan(p) => assert_eq!(p.pipeline, 0),
        Route::D3d12(f) => panic!("stayed on D3D12: {f}"),
    }
    assert_eq!(bridge.va_base(), Some(w.va_base()));
    // Without a footprint nothing runs on Vulkan.
    assert_eq!(
        bridge.route(id, None).fallback(),
        Some(&Fallback::UnknownFootprint)
    );
    // Partly outside what is bound.
    let wide = [Range::new(TITLE + G - 8, 16)];
    assert_eq!(
        bridge.route(id, Some(&wide)).fallback(),
        Some(&Fallback::NotInWindow)
    );
    assert_eq!(bridge.counters().vulkan(), 1);
    assert_eq!(
        bridge.counters().fallbacks(),
        vec![("not-in-window", 3), ("unknown-footprint", 1)]
    );
    assert_eq!(
        fake.made.load(Ordering::Relaxed),
        1,
        "routing makes nothing"
    );
}

#[test]
fn refusals_are_kept_and_never_retried() {
    let _s = serial();
    let fake = Fake::new();
    let bridge = Bridge::new(Arc::clone(&fake), Policy::default(), 32, false);
    // Not a console container: refused by the translator, once.
    let junk = b"not a shader container".to_vec();
    let id = bridge.prepare(&junk);
    assert_eq!(id, ProgramId::of(&junk));
    for _ in 0..100 {
        assert_eq!(bridge.prepare(&junk), id);
        assert!(matches!(
            bridge.route(id, Some(&[])),
            Route::D3d12(Fallback::Untranslated(_))
        ));
    }
    assert_eq!(bridge.counters().programs(), (0, 1));
    assert_eq!(fake.made.load(Ordering::Relaxed), 0);
    // A driver refusal is kept the same way.
    let failing = Arc::new(Fake {
        caps: caps(),
        made: AtomicUsize::new(0),
        fail: true,
    });
    let b2 = Bridge::new(failing, Policy::default(), 32, false);
    let id = ProgramId([1; 32]);
    assert!(matches!(
        b2.prepare_spirv(id, &add_one()),
        Route::D3d12(Fallback::PipelineFailed(_))
    ));
    assert!(matches!(
        b2.route(id, Some(&[])),
        Route::D3d12(Fallback::PipelineFailed(_))
    ));
    // Never seen: preparing.
    assert_eq!(
        b2.route(ProgramId([2; 32]), None).fallback(),
        Some(&Fallback::Preparing)
    );
}

#[test]
fn a_host_without_waves_of_32_translates_nothing() {
    let _s = serial();
    let fake = Fake::new();
    let bridge = Bridge::new(Arc::clone(&fake), Policy::default(), 64, false);
    let id = bridge.prepare(b"anything");
    assert_eq!(
        bridge.route(id, Some(&[])).fallback(),
        Some(&Fallback::HostWaveNot32(64))
    );
    assert_eq!(fake.made.load(Ordering::Relaxed), 0);
}

#[test]
fn the_worker_makes_pipelines_off_the_calling_thread() {
    let _s = serial();
    let fake = Fake::new();
    let bridge = Bridge::new(Arc::clone(&fake), Policy::default(), 32, true);
    let ids: Vec<ProgramId> = (0..8u8).map(|k| bridge.prepare(&[k; 40])).collect();
    assert!(bridge.settle(10_000));
    for id in ids {
        assert!(matches!(
            bridge.route(id, None),
            Route::D3d12(Fallback::Untranslated(_))
        ));
    }
    assert_eq!(bridge.counters().programs(), (0, 8));
}

/// The cost of the default path: off, `larp-gpu` holds no bridge, so a
/// dispatch pays one `Option` test. On, a dispatch of a refused program pays
/// one map read and translates or makes nothing again.
#[test]
fn fallback_costs_nothing_but_a_lookup() {
    let _s = serial();
    let off: Option<Bridge<Fake>> = None;
    assert!(
        off.as_ref()
            .map(|b| b.route(ProgramId([0; 32]), None))
            .is_none()
    );
    let fake = Fake::new();
    let bridge = Bridge::new(Arc::clone(&fake), Policy::default(), 32, false);
    let id = bridge.prepare(b"junk");
    let start = std::time::Instant::now();
    for _ in 0..100_000 {
        assert!(bridge.route(id, None).fallback().is_some());
    }
    let per = start.elapsed().as_nanos() / 100_000;
    assert_eq!(fake.made.load(Ordering::Relaxed), 0);
    assert_eq!(
        bridge.counters().programs(),
        (0, 1),
        "translated once, not per dispatch"
    );
    eprintln!("route of a refused program: {per} ns");
}

#[test]
fn push_constants_follow_larp_spirv_layout() {
    let p = Program {
        id: ProgramId([0; 32]),
        pipeline: (),
        req: Requirements {
            push_bytes: 48,
            subgroup32: true,
            local_size: [64, 1, 1],
        },
        user_sgprs: 4,
        layout: Vec::new(),
        stats: Default::default(),
    };
    let push = push_for(&p, 0x1122_3344_5566_7788, [0xAA, 0xBB], 0xCC, &[1, 2]);
    assert_eq!(push.user, [1, 2, 0, 0]);
    let b = push.bytes(48);
    assert_eq!(b.len(), 48);
    assert_eq!(
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        0x1122_3344_5566_7788
    );
    assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 0xAA);
    assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 0xBB);
    assert_eq!(u64::from_le_bytes(b[24..32].try_into().unwrap()), 0xCC);
    assert_eq!(u32::from_le_bytes(b[32..36].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(b[36..40].try_into().unwrap()), 2);
}

// ---- a real Vulkan device --------------------------------------------------

fn device() -> Option<vk::Vk> {
    match vk::Vk::open(&vk::OpenOptions::default()) {
        Ok(v) => {
            eprintln!("vulkan device: {:?}", v.caps());
            Some(v)
        }
        Err(e) => {
            eprintln!("skipped: no Vulkan device ({e})");
            None
        }
    }
}

/// A console program translated by `larp-spirv` runs on the device: the
/// window's sparse buffer has memory bound at a title address, the program
/// reaches it through `va_base`, and the dispatch waits on the GPU for the
/// timeline value the other API would signal, then signals the next.
#[test]
fn a_translated_program_runs_through_the_window_in_timeline_order() {
    let _s = serial();
    let Some(dev) = device() else { return };
    if !dev.caps().sparse_buffer {
        eprintln!("skipped: no sparse buffers on {}", dev.caps().name);
        return;
    }
    let dev = Arc::new(dev);
    // lavapipe's subgroups are its SIMD width; this program reads no lanes.
    let policy = Policy {
        any_subgroup_when_lane_free: true,
        ..Policy::default()
    };
    let bridge = Bridge::new(Arc::clone(&dev), policy, 32, false);
    let s = add_one();
    assert_eq!(s.stats.subgroup_ops, 0);
    let id = ProgramId([3; 32]);
    let program = match bridge.prepare_spirv(id, &s) {
        Route::Vulkan(p) => p,
        Route::D3d12(f) => panic!("refused: {f}"),
    };

    let mut window = dev.create_window(TITLE, 16 * G, false).expect("window");
    let granule = window.window.granule();
    assert!(granule <= G, "granule {granule:#x}");
    let memory = dev.allocate(G, true).expect("memory");
    dev.bind(
        &mut window,
        Range::new(TITLE + 2 * G, G),
        Some((&memory, 0)),
    )
    .expect("bind");
    bridge.set_window(Some(window.window.clone()));
    let va_base = bridge.va_base().unwrap();
    assert_eq!(
        window.window.translate(TITLE + 2 * G),
        Some(window.window.device_base() + 2 * G)
    );

    // The descriptor table at title +2G, the data at +2G+4K.
    let table = TITLE + 2 * G;
    let data = table + 0x1000;
    let mapped = dev.map(&memory).expect("map");
    let words =
        |at: u64| -> *mut u32 { unsafe { mapped.add((at - table) as usize).cast::<u32>() } };
    for (k, w) in vsharp(data, 64 * 4).into_iter().enumerate() {
        unsafe { words(table).add(k).write_volatile(w) };
    }
    for lane in 0..64 {
        unsafe {
            words(data)
                .add(lane)
                .write_volatile((lane as f32 * 0.5).to_bits())
        };
    }

    let footprint = [Range::new(table, 16), Range::new(data, 256)];
    let routed = match bridge.route(id, Some(&footprint)) {
        Route::Vulkan(p) => p,
        Route::D3d12(f) => panic!("stayed on D3D12: {f}"),
    };
    assert!(Arc::ptr_eq(&routed, &program));

    let timeline = dev.timeline_semaphore(0).expect("timeline");
    let submitter = vk::Submitter::new(&dev, timeline).expect("submitter");
    let mut tl = timeline::Timeline::new(0);
    let user = [table as u32, (table >> 32) as u32];
    let run = |h: timeline::Handoff| {
        let d = vk::Dispatch {
            pipeline: &routed.pipeline,
            push: push_for(&routed, va_base, [0, 0], 0, &user),
            groups: [1, 1, 1],
            label: 0,
        };
        submitter
            .submit(&dev, &[d], h.d3d12_signal, h.vk_signal)
            .expect("submit");
    };
    let read = |lane: usize| f32::from_bits(unsafe { words(data).add(lane).read_volatile() });

    let h = tl.handoff().unwrap();
    run(h);
    // The dispatch waits on the GPU for the value "D3D12" has not signalled.
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert_eq!(dev.semaphore_value(timeline).unwrap(), 0);
    assert_eq!(read(5), 2.5, "nothing ran before the wait was met");
    // D3D12's signal, from the CPU here.
    dev.signal_semaphore(timeline, h.d3d12_signal).unwrap();
    dev.wait_semaphore(timeline, h.vk_signal, 10_000_000_000)
        .expect("the dispatch signals");
    tl.observe(dev.semaphore_value(timeline).unwrap()).unwrap();
    for lane in 0..64 {
        assert_eq!(read(lane), lane as f32 * 0.5 + 1.0, "lane {lane}");
    }
    // Again: the command buffer is reused once its value is reached.
    let h2 = tl.handoff().unwrap();
    assert!(h2.d3d12_signal > h.vk_signal);
    run(h2);
    dev.signal_semaphore(timeline, h2.d3d12_signal).unwrap();
    dev.wait_semaphore(timeline, h2.vk_signal, 10_000_000_000)
        .expect("second dispatch");
    tl.observe(dev.semaphore_value(timeline).unwrap()).unwrap();
    assert_eq!(read(63), 63.0 * 0.5 + 2.0);
    assert_eq!(submitter.slots(), 1);
    // A submission that would not move the timeline forward is refused.
    assert!(submitter.submit(&dev, &[], 9, 9).is_err());

    // Unbound, the same dispatch stays on D3D12.
    dev.bind(&mut window, Range::new(TITLE + 2 * G, G), None)
        .expect("unbind");
    bridge.set_window(Some(window.window.clone()));
    assert_eq!(
        bridge.route(id, Some(&footprint)).fallback(),
        Some(&Fallback::NotInWindow)
    );

    dev.unmap(&memory);
    submitter.destroy(&dev);
    dev.destroy_semaphore(timeline);
    drop(routed);
    drop(program);
    for p in bridge.drain() {
        assert!(routed_owner(p, &dev).is_some());
    }
    dev.destroy_window(window);
    dev.free(memory);
}

fn routed_owner(p: Arc<Program<vk::Pipeline>>, dev: &vk::Vk) -> Option<()> {
    // Held by the test's own handles too; the pipeline goes with the device then.
    let p = Arc::try_unwrap(p).ok()?;
    dev.destroy_pipeline(p.pipeline);
    Some(())
}

/// Reads two descriptors from the table whose 32-bit title address the root
/// layout puts in s0 (high half s1 = 0): a raw source in slot 0 and a
/// structured destination in slot 1. Each lane loads its float from the
/// source, adds 1.0 and stores it at record `lane` of the destination.
fn table_copy() -> (NativeProgram, Spirv) {
    let mut body = s_load_dwordx4(8, 0).to_vec();
    let mut slot1 = s_load_dwordx4(12, 0);
    slot1[1] |= vsharp::SLOT_BYTES as u32; // offset 0x20: the next slot
    body.extend(slot1);
    body.push(vop2(0x1A, 1, 0x82, 0)); // v_lshlrev_b32 v1, 2, v0
    body.extend(mubuf(0x0C, 2, 1, 8)); // buffer_load_dword v2, v1, s[8:11] offen
    body.push(vop2(0x03, 2, 0xF2, 2)); // v_add_f32 v2, 1.0, v2
    let mut store = mubuf(0x1C, 2, 0, 12); // buffer_store_dword v2, v0, s[12:15]
    store[0] &= !(1 << 12); // not offen,
    store[0] |= 1 << 13; // idxen: v0 is the record
    body.extend(store);
    let mut native = program(&body);
    native.layout = vec![larp_shader::RootParam {
        root: larp_shader::RootType::Table,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    larp_shader::emit::set_host_max_wave(32);
    let spirv = larp_spirv::compute_program(&native).expect("translates");
    (native, spirv)
}

/// The in-frame path with every part of its own: title memory in blocks
/// ([`TitleHeaps`]) bound into the window at their title addresses, a
/// descriptor table below 4 GiB whose slots hold console V#s made by
/// [`vsharp`] (raw and structured), the user SGPRs filled from the root
/// layout ([`layout`]), and a program whose source crosses a block edge.
/// The structured view's record count bounds the stores, as on the console.
#[test]
fn console_vsharps_in_title_blocks_run_through_the_window() {
    let _s = serial();
    let Some(dev) = device() else { return };
    if !dev.caps().sparse_buffer {
        eprintln!("skipped: no sparse buffers on {}", dev.caps().name);
        return;
    }
    let dev = Arc::new(dev);
    let policy = Policy {
        any_subgroup_when_lane_free: true,
        ..Policy::default()
    };
    let bridge = Bridge::new(Arc::clone(&dev), policy, 32, false);
    let (native, s) = table_copy();
    assert_eq!(s.stats.subgroup_ops, 0);
    let id = ProgramId([4; 32]);
    let program = match bridge.prepare_spirv(id, &s) {
        Route::Vulkan(p) => p,
        Route::D3d12(f) => panic!("refused: {f}"),
    };

    const LOW: u64 = 0x4000_0000;
    const BLOCK: u64 = 1 << 20;
    let mut window = dev.create_window(LOW, 8 * BLOCK, false).expect("window");
    assert!(BLOCK.is_multiple_of(window.window.granule()));
    let mut heaps = TitleHeaps::<(vk::Memory, usize)>::new(BLOCK).unwrap();

    let table = LOW + 0x100;
    let src = LOW + BLOCK - 0x80; // 32 lanes in block 0, 32 in block 1
    let dst = LOW + 2 * BLOCK + 0x40;
    let source = BufferDesc::raw(src, 64 * 4);
    // 60 records of 16 bytes: lanes 60-63 store past the view, which drops them.
    let dest = BufferDesc::structured(dst, 16, 60);
    let slots = Range::new(table, 2 * vsharp::SLOT_BYTES);
    let footprint = [slots, source.reach(), Range::new(dst, 64 * 16)];
    for r in footprint {
        heaps
            .ensure(r, |block| {
                let m = dev.allocate(block.len, true).map_err(|e| e.to_string())?;
                dev.bind(&mut window, block, Some((&m, 0)))
                    .map_err(|e| e.to_string())?;
                let at = dev.map(&m).map_err(|e| e.to_string())? as usize;
                Ok((m, at))
            })
            .expect("blocks");
    }
    assert_eq!(heaps.len(), 3);
    bridge.set_window(Some(window.window.clone()));
    let va_base = bridge.va_base().unwrap();

    let write = |at: u64, bytes: &[u8]| {
        let pieces = heaps.pieces(Range::new(at, bytes.len() as u64)).unwrap();
        let mut from = 0;
        for (p, (_, base)) in pieces {
            let n = p.len as usize;
            // SAFETY: mapped block memory, `offset + len` inside it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes[from..].as_ptr(),
                    (*base as *mut u8).add(p.offset as usize),
                    n,
                )
            };
            from += n;
        }
    };
    let read = |at: u64| -> f32 {
        let (p, (_, base)) = heaps.pieces(Range::new(at, 4)).unwrap().remove(0);
        // SAFETY: as above.
        f32::from_bits(unsafe {
            (*base as *const u8)
                .add(p.offset as usize)
                .cast::<u32>()
                .read_unaligned()
        })
    };
    write(table, &source.slot().unwrap());
    write(table + vsharp::SLOT_BYTES, &dest.slot().unwrap());
    let floats: Vec<u8> = (0..64)
        .flat_map(|l| (l as f32 * 0.25).to_le_bytes())
        .collect();
    write(src, &floats);
    let sentinel: Vec<u8> = (0..64 * 4).flat_map(|_| (-7.0f32).to_le_bytes()).collect();
    write(dst, &sentinel);

    let routed = match bridge.route(id, Some(&footprint)) {
        Route::Vulkan(p) => p,
        Route::D3d12(f) => panic!("stayed on D3D12: {f}"),
    };
    assert!(Arc::ptr_eq(&routed, &program));
    let user = user_sgprs(&native.layout, routed.user_sgprs, |slot| {
        (slot == 0).then_some(RootArg::Table(table))
    })
    .expect("user SGPRs");
    assert_eq!(user, [table as u32, 0, 0, 0]);

    let timeline = dev.timeline_semaphore(0).expect("timeline");
    let submitter = vk::Submitter::new(&dev, timeline).expect("submitter");
    let mut tl = timeline::Timeline::new(0);
    let h = tl.handoff().unwrap();
    let d = vk::Dispatch {
        pipeline: &routed.pipeline,
        push: push_for(&routed, va_base, [table, 0], 0, &user),
        groups: [1, 1, 1],
        label: 0,
    };
    submitter
        .submit(&dev, &[d], h.d3d12_signal, h.vk_signal)
        .expect("submit");
    dev.signal_semaphore(timeline, h.d3d12_signal).unwrap();
    dev.wait_semaphore(timeline, h.vk_signal, 10_000_000_000)
        .expect("the dispatch signals");
    for lane in 0..64u64 {
        let got = read(dst + 16 * lane);
        if lane < 60 {
            assert_eq!(got, lane as f32 * 0.25 + 1.0, "lane {lane}");
        } else {
            assert_eq!(got, -7.0, "lane {lane} is past the view's records");
        }
        // The bytes between records are not the view's.
        assert_eq!(read(dst + 16 * lane + 4), -7.0, "lane {lane} +4");
    }
    // An unmade block: the same dispatch with a footprint reaching it stays.
    let far = Range::new(LOW + 6 * BLOCK, 4);
    assert!(!heaps.holds(far));
    assert_eq!(
        bridge.route(id, Some(&[far])).fallback(),
        Some(&Fallback::NotInWindow)
    );

    submitter.destroy(&dev);
    dev.destroy_semaphore(timeline);
    drop(routed);
    drop(program);
    for p in bridge.drain() {
        assert!(routed_owner(p, &dev).is_some());
    }
    dev.destroy_window(window);
    for (_, (m, _)) in heaps.drain() {
        dev.unmap(&m);
        dev.free(m);
    }
}

/// The pipeline of a real program is made with `requiredSubgroupSize = 32`
/// on a device that offers it, and refused with a reason on one that does not.
#[test]
fn subgroup_size_is_asked_for_or_refused() {
    let _s = serial();
    let Some(dev) = device() else { return };
    let dev = Arc::new(dev);
    let bridge = Bridge::new(Arc::clone(&dev), Policy::default(), 32, false);
    let route = bridge.prepare_spirv(ProgramId([9; 32]), &add_one());
    let c = dev.caps();
    match route {
        Route::Vulkan(p) => {
            assert!(c.subgroup32 || c.subgroup_size == 32);
            assert_eq!(p.req.subgroup32, c.subgroup32);
        }
        Route::D3d12(f) => {
            assert_eq!(f, Fallback::NeedsSubgroup32, "{}", c.name);
            assert!(!c.subgroup32 && c.subgroup_size != 32);
        }
    }
    for p in bridge.drain() {
        routed_owner(p, &dev);
    }
}

// ---- D3D12 interop (Windows) ----------------------------------------------

#[cfg(windows)]
mod interop {
    use super::*;
    use crate::d3d12;
    use crate::handle::SharedHandle;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;

    fn d3d12_device() -> Option<ID3D12Device> {
        let mut device: Option<ID3D12Device> = None;
        match unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) } {
            Ok(()) => device,
            Err(e) => {
                eprintln!("skipped: no D3D12 device ({e})");
                None
            }
        }
    }

    /// Export, import, close: the handle lives only across the import, and
    /// an export that fails leaves nothing open.
    #[test]
    fn shared_handles_are_closed_after_import() {
        let _s = serial();
        let Some(device) = d3d12_device() else { return };
        let before = SharedHandle::live();
        match d3d12::export_fence(&device, 0) {
            Ok((fence, handle)) => {
                assert_eq!(SharedHandle::live(), before + 1);
                let imported = vk::Vk::open(&vk::OpenOptions {
                    luid: Some(d3d12::luid(&device)),
                    interop: true,
                })
                .map_err(|e| e.to_string())
                .and_then(|v| match v.import_fence(&handle) {
                    Ok(s) => {
                        v.destroy_semaphore(s);
                        Ok(())
                    }
                    Err(e) => Err(e.to_string()),
                });
                eprintln!("fence import: {imported:?}");
                drop(handle);
                assert_eq!(SharedHandle::live(), before);
                drop(fence);
            }
            Err(e) => {
                eprintln!("no shared fence here ({e})");
                assert_eq!(SharedHandle::live(), before);
            }
        }
    }

    /// Opens the whole bridge on the D3D12 device. Where interop exists (a
    /// card on Windows), D3D12 signals and Vulkan sees it, Vulkan signals
    /// and D3D12 sees it, with no CPU wait in between; elsewhere (Wine) the
    /// refusal names its reason.
    #[test]
    fn the_shared_timeline_orders_both_queues() {
        let _s = serial();
        let Some(device) = d3d12_device() else { return };
        let live = match d3d12::Live::open(
            &device,
            Policy::default(),
            32,
            Some(Range::new(TITLE, 256 * G)),
        ) {
            Ok(l) => l,
            Err(f) => {
                eprintln!("bridge stays off: {f}");
                assert!(
                    matches!(f, Fallback::NoDevice(_) | Fallback::NoInterop(_)),
                    "{f}"
                );
                return;
            }
        };
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .unwrap();
        let h = live.run(&queue, &[]).expect("hand-off");
        live.vk
            .wait_semaphore(live.fence.semaphore, h.vk_signal, 10_000_000_000)
            .expect("Vulkan reached its signal after D3D12's");
        let fence = &live.fence.fence;
        let start = std::time::Instant::now();
        while unsafe { fence.GetCompletedValue() } < h.vk_signal {
            assert!(
                start.elapsed().as_secs() < 10,
                "D3D12 never saw Vulkan's signal"
            );
            std::thread::yield_now();
        }
        assert_eq!(live.fence.observe().unwrap(), h.vk_signal);
        let h2 = live.run(&queue, &[]).expect("second hand-off");
        assert_eq!(h2.d3d12_signal, h.vk_signal + 1);
        match live.share_heap(&device, Range::new(TITLE, 4 * G)) {
            Ok(_) => assert!(live.bridge.va_base().is_some()),
            Err(e) => eprintln!("no shared heap in the window here: {e}"),
        }
    }
}
