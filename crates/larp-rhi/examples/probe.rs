use larp_rhi::*;
use larp_rhi::conformance::*;
fn main() {
    let step: u32 = std::env::args().nth(1).unwrap().parse().unwrap();
    let dev = vk::VkDevice::new(&vk::Options { resource_slots: 1024, sampler_slots: 16, ..Default::default() }).unwrap();
    let h = Harness::new(dev).unwrap();
    eprintln!("harness caps {:?}", h.dev.caps());
    let p = h.dev.create_compute_pipeline(&ComputeDesc { code: shaders::CS_FILL, subgroup: None, label: "f" }).unwrap();
    eprintln!("pipeline");
    if step == 0 { return; }
    let b = h.device_buffer(4096, BufferUsage::STORAGE).unwrap();
    h.dev.write_descriptor(&h.res, 3, View::StorageBuffer { buffer: &b, offset: 0, size: 4096 });
    eprintln!("descriptor");
    h.run(QueueKind::Graphics, |l| {
        l.set_pipeline(&p);
        if step >= 2 { l.set_descriptor_heaps(&h.res, &h.smp); }
        if step >= 3 { l.push(0, &[3, 7, 11, 10]); }
        if step >= 4 { l.dispatch(1, 1, 1); }
    }).unwrap();
    eprintln!("ran step {step}");
}
