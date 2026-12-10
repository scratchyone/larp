//! Hand-written compute programs for the harness's own demo and tests, and
//! a compute-only container writer until the generator's
//! (`larp_shader_fuzz::container`, HOME-3018) lands.
//!
//! Every demo program follows the generator's convention: user SGPRs `s0`
//! the UAV table (root parameter 0), `s1` the SRV table (parameter 1),
//! `s2..s5` four root constants (parameter 2), `s6` the group id in x,
//! `v0` the thread id; it stores result `k` of thread `t` at byte
//! `t * 4 + k * 256` of the UAV table's first view. Code comes from
//! `tools/demo/*.s` (assembled by `tools/demo/assemble.sh` with LLVM's
//! `llvm-mc -mcpu=gfx1030`).

use larp_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

/// The generator's compute layout around `code` (little-endian words).
pub fn cs_program(code: &[u8], threads: u32, wave64: bool, vgprs: u16, lds_bytes: u32) -> NativeProgram {
    let param = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 1,
        dwords: 4,
        user_data: slot,
        slot,
    };
    // rsrc2: 6 user SGPRs, group id x (bit 7), one thread id VGPR, LDS in 512-byte granules.
    let rsrc2 = 6 << 1 | 1 << 7 | lds_bytes.div_ceil(512) << 15;
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout: vec![
            param(RootType::Table, 1, 0, 0),
            param(RootType::Table, 1, 1, 1),
            param(RootType::Constants, 4, 2, 2),
        ],
        used: vec![used(ResourceType::Uav, 0), used(ResourceType::Srv, 1)],
        io: StageIo::Cs(ComputeIo { rsrc2, threads: [threads, 1, 1] }),
        code: code.to_vec(),
    }
}

fn root_raw(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 3,
        RootType::ImmediateSampler => 4,
        RootType::ResourceHeap => 5,
        RootType::SamplerHeap => 6,
        RootType::Other(n) => n,
    }
}

fn kind_raw(k: ResourceType) -> u8 {
    match k {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(n) => n,
    }
}

/// A console container holding compute program `p` (the layout
/// `larp_shader::native` reads). Compute only.
pub fn cs_container(p: &NativeProgram) -> Vec<u8> {
    fn w32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn w64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    let StageIo::Cs(io) = &p.io else { panic!("cs_container: a compute program") };
    const RECORD: usize = 0x68;
    const STAGE: usize = RECORD + 0x54;
    const LAYOUT: usize = STAGE + 0x34;
    let used_at = LAYOUT + 20 * p.layout.len();
    let code_at = (used_at + 20 * p.used.len()).next_multiple_of(256);
    let mut payload = vec![0u8; code_at];
    w64(&mut payload, 0, 6);
    for slot in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        w64(&mut payload, slot, 0xDEAD_BEEF_DEAD_BEEF);
    }
    w64(&mut payload, 0x60, RECORD as u64);
    w64(&mut payload, RECORD, code_at as u64);
    w64(&mut payload, RECORD + 8, p.code.len() as u64);
    w32(&mut payload, RECORD + 0x14, if p.wave64 { 0 } else { 1 << 5 });
    w64(&mut payload, RECORD + 0x28, LAYOUT as u64);
    w64(&mut payload, RECORD + 0x30, used_at as u64);
    w32(&mut payload, RECORD + 0x38, p.layout.len() as u32);
    w32(&mut payload, RECORD + 0x3c, p.used.len() as u32);
    w32(&mut payload, RECORD + 0x4c, io.lds_bytes());
    w32(&mut payload, RECORD + 0x50, u32::from(p.vgprs));
    w32(&mut payload, STAGE + 0x24, io.rsrc2);
    for (axis, size) in io.threads.into_iter().enumerate() {
        w32(&mut payload, STAGE + 0x28 + 4 * axis, size);
    }
    for (i, l) in p.layout.iter().enumerate() {
        let at = LAYOUT + 20 * i;
        w32(&mut payload, at, root_raw(l.root));
        w32(&mut payload, at + 4, l.table_offset_dwords);
        w32(&mut payload, at + 8, l.sgprs);
        w32(&mut payload, at + 12, l.base_register);
        payload[at + 16] = l.user_data;
        payload[at + 17] = l.slot;
    }
    for (i, u) in p.used.iter().enumerate() {
        let at = used_at + 20 * i;
        payload[at] = kind_raw(u.kind);
        payload[at + 1] = root_raw(u.root) as u8;
        w32(&mut payload, at + 4, u.table_offset_dwords);
        w32(&mut payload, at + 8, u.lower_bound);
        w32(&mut payload, at + 12, u.stride);
        payload[at + 16] = u.dwords;
        payload[at + 17] = u.user_data;
        payload[at + 18] = u.slot;
    }
    payload.extend_from_slice(&p.code);

    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101_u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    let mut packed = vec![0; zlib_rs::compress_bound(fssm.len())];
    let (packed, status) = zlib_rs::compress_slice(&mut packed, &fssm, Default::default());
    assert_eq!(status, zlib_rs::ReturnCode::Ok);

    const DXIL_PART: usize = 36;
    const PART_DATA: usize = DXIL_PART + 8;
    const XDAT: usize = PART_DATA + 24;
    const BLOB: usize = XDAT + 24;
    let mut c = vec![0u8; BLOB];
    c[..4].copy_from_slice(b"DXBC");
    w32(&mut c, 20, 1);
    w32(&mut c, 28, 1);
    w32(&mut c, 32, DXIL_PART as u32);
    c[DXIL_PART..DXIL_PART + 4].copy_from_slice(b"DXIL");
    w32(&mut c, PART_DATA, 0x50066);
    c[PART_DATA + 8..PART_DATA + 12].copy_from_slice(b"DXIL");
    w32(&mut c, PART_DATA + 12, 0x106);
    c[XDAT..XDAT + 4].copy_from_slice(b"XDAT");
    w32(&mut c, XDAT + 4, 1);
    w32(&mut c, XDAT + 8, 0x24);
    w32(&mut c, XDAT + 12, 0x0d);
    w32(&mut c, XDAT + 16, (BLOB - PART_DATA) as u32);
    w32(&mut c, XDAT + 20, (24 + packed.len()) as u32);
    c.extend(b"XBCH");
    c.extend(3_u32.to_le_bytes());
    c.extend((packed.len() as u64).to_le_bytes());
    c.extend((fssm.len() as u64).to_le_bytes());
    c.extend_from_slice(packed);
    let size = c.len().next_multiple_of(4);
    c.resize(size, 0);
    w32(&mut c, 24, size as u32);
    w32(&mut c, DXIL_PART + 4, (size - PART_DATA) as u32);
    w32(&mut c, PART_DATA + 4, ((size - PART_DATA) / 4) as u32);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_reads_back() {
        let code = [0xBF81_0000u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let p = cs_program(&code, 64, false, 8, 1024);
        let c = cs_container(&p);
        let parsed = larp_shader::Container::parse(&c).unwrap();
        let part = parsed.part(larp_shader::FourCC::DXIL).unwrap();
        let back = larp_shader::native_programs(part.data).unwrap();
        assert_eq!(back, vec![p]);
    }
}
