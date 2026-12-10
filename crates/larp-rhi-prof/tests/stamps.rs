//! gpuprof's capture and cardzones' list stamps on a real Vulkan device
//! (lavapipe on the boats, any card elsewhere). Skipped, said, when there is
//! no Vulkan device.

use larp_rhi::vk::{Options, VkDevice};
use larp_rhi::{CommandList, Device, QueueKind};
use larp_rhi_prof::clock::Clocks;
use larp_rhi_prof::stamps::{Capture, ListStamps};

fn device() -> Option<VkDevice> {
    match VkDevice::new(&Options { resource_slots: 64, sampler_slots: 16, ..Default::default() }) {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("no Vulkan device, skipped: {e:#}");
            None
        }
    }
}

fn run(dev: &VkDevice, record: impl FnOnce(&mut <VkDevice as Device>::List)) {
    let tl = dev.create_timeline(0).unwrap();
    let mut l = dev.create_list(QueueKind::Graphics).unwrap();
    l.begin().unwrap();
    record(&mut l);
    l.end().unwrap();
    dev.submit(QueueKind::Graphics, &[&l], &[], &[(&tl, 1)]).unwrap();
    assert!(dev.wait_timeline(&tl, 1, 20_000).unwrap());
}

#[test]
fn capture_chunks_resolve_and_reuse() {
    let Some(dev) = device() else { return };
    // 4 chunks of 8: two lists take 12 and 9 stamps (2 chunks each); a third finds none left.
    let cap = Capture::new(&dev, 32, 8).unwrap();
    for round in 0..2 {
        cap.begin(&dev);
        let (mut a, mut b, mut c) = (cap.open(), cap.open(), cap.open());
        assert!((0..12).all(|i| cap.room(&mut a, i)));
        assert!((0..9).all(|i| cap.room(&mut b, i)));
        assert!(!cap.room(&mut c, 0), "round {round}: the pool is used up");
        assert_eq!(cap.dropped(), 1);
        // Interleaved stamps of the two lists, each resolving its own at its close.
        run(&dev, |l| {
            for i in 0..12 {
                cap.stamp(l, &a, i);
            }
            cap.resolve(l, &a, 12);
        });
        assert!(cap.read(&b, 9).is_none(), "b's stamps not written yet");
        run(&dev, |l| {
            for i in 0..8 {
                cap.stamp(l, &b, i);
            }
            cap.stamp_alone(l, &b, 8);
            cap.resolve(l, &b, 8);
        });
        let ta = cap.read(&a, 12).expect("a's stamps");
        let tb = cap.read(&b, 9).expect("b's stamps");
        assert!(ta.windows(2).all(|w| w[1] >= w[0]), "{ta:?}");
        assert!(tb.windows(2).all(|w| w[1] >= w[0]), "{tb:?}");
        assert!(tb[0] >= ta[11], "b ran after a");
        // A capture that begins anew leaves the old slots unread.
        let _ = cap.begin(&dev);
        assert!(cap.read(&a, 12).is_none());
    }
}

#[test]
fn list_stamps_close_and_probe() {
    let Some(dev) = device() else { return };
    let s = ListStamps::new(&dev, QueueKind::Graphics, 16).unwrap();
    for probed in [false, true] {
        run(&dev, |l| {
            s.begin(l);
            for i in 0..5 {
                s.mark(l, i);
            }
            s.close(l, 5, probed);
        });
        let n = 6 + u32::from(probed);
        let t = s.read(n);
        assert!(t.iter().all(|&v| v != 0), "probed {probed}: {t:?}");
        assert!(t.windows(2).all(|w| w[1] >= w[0]), "probed {probed}: {t:?}");
    }
}

#[test]
fn clocks_have_rates_and_calibrations() {
    let Some(dev) = device() else { return };
    let c = Clocks::read(&dev);
    assert!(c.hz[0] > 0 && c.bits[0] > 0);
    if let Some((card, cpu)) = c.calibration[0] {
        assert!(card != 0 && cpu != 0);
    } else {
        eprintln!("no calibrated timestamps on this device");
    }
}
