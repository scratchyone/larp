use larp_rhi::*;
use larp_rhi::conformance::*;
fn main() {
    let step: u32 = std::env::args().nth(1).unwrap().parse().unwrap();
    let dev = vk::VkDevice::new(&vk::Options { resource_slots: 1024, sampler_slots: 16, ..Default::default() }).unwrap();
    let h = Harness::new(dev).unwrap();
    eprintln!("harness caps {:?}", h.dev.caps());
    if step == 9 {
        let spv = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/cs_bda.spv")).unwrap();
        let p = h.dev.create_compute_pipeline(&ComputeDesc { code: ShaderCode { dxil: &[], spirv: &spv }, subgroup: None, label: "bda" }).unwrap();
        let b = h.device_buffer(4096, BufferUsage::STORAGE).unwrap();
        let rb = h.readback(4096).unwrap();
        let a = h.dev.device_address(&b);
        h.run(QueueKind::Graphics, |l| {
            l.set_pipeline(&p);
            if std::env::var_os("HEAPS").is_some() { l.set_descriptor_heaps(&h.res, &h.smp); }
            l.push(0, &[a as u32, (a >> 32) as u32, 64, 0, 5, 0, 0, 0]);
            l.dispatch(1, 1, 1);
            l.barriers(&[GlobalBarrier { sync_before: Stage::ALL, sync_after: Stage::ALL, access_before: Access::COMMON, access_after: Access::COMMON }], &[], &[]);
            l.copy_buffer(&b, 0, &rb, 0, 4096);
        }).unwrap();
        eprintln!("bda {:?}", &h.read(&rb, 32));
        return;
    }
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
