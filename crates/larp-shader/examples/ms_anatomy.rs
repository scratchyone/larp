//! ms_anatomy <created-shaders.bin> <out.tsv>
//! One row per distinct mesh program: its group shape, outputs and the
//! console instructions that decide how it can be lowered on the host.
use larp_shader::native::{HwStage, StageIo};
use std::collections::{BTreeMap, HashSet};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(
        f,
        "idx\thash\tthreads\tmax_v\tmax_p\ttopo\tlds\twave64\tvgprs\tvtx_rows\tvtx_fp16_rows\tprim_rows\tinsts\tsendmsg\tds_ops\tbarrier\texp_pos\texp_param\texp_prim\treadlane\tdpp_or_swizzle\tvmem_store\tatomic\tloops"
    )
    .unwrap();
    let mut seen = HashSet::new();
    let mut o = 8;
    let mut idx = 0usize;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        idx += 1;
        let i = idx - 1;
        let Ok(c) = larp_shader::Container::parse(raw) else { continue };
        let Some(d) = c.part(larp_shader::FourCC::DXIL) else { continue };
        let Ok(progs) = larp_shader::native_programs(d.data) else { continue };
        let Some(p) = progs.into_iter().find(|p| p.stage == HwStage::Ms) else { continue };
        let StageIo::Ms(ms) = &p.io else { continue };
        let h = blake3::hash(raw);
        let hash = format!("{:016x}", u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()));
        if !seen.insert(hash.clone()) {
            continue;
        }
        let vtx: Vec<_> = ms.outputs.iter().filter(|x| x.param & 0x80 == 0).collect();
        let prim = ms.outputs.len() - vtx.len();
        let fp16 = vtx.iter().filter(|x| x.fp16).count();
        let insts = larp_shader::gfx10::decode(&p.code).unwrap_or_default();
        let mut names: BTreeMap<&str, usize> = BTreeMap::new();
        let mut exp = [0usize; 3];
        let mut loops = 0;
        for (k, i) in insts.iter().enumerate() {
            let name = i.name().unwrap_or("?");
            *names.entry(name).or_default() += 1;
            if name == "exp" {
                let t = (i.words[0] >> 4) & 0x3f;
                match t {
                    12..=15 => exp[0] += 1,
                    20 => exp[2] += 1,
                    32..=63 => exp[1] += 1,
                    _ => {}
                }
            }
            if name.starts_with("s_cbranch") || name == "s_branch" {
                if ((i.words[0] & 0xffff) as u16 as i16) < 0 {
                    loops += 1;
                }
            }
            let _ = k;
        }
        let count = |pred: &dyn Fn(&str) -> bool| names.iter().filter(|(n, _)| pred(n)).map(|(_, c)| c).sum::<usize>();
        writeln!(
            f,
            "{i}\t{hash}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{fp16}\t{prim}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{loops}",
            ms.threads,
            ms.max_vertices,
            ms.max_primitives,
            ms.topology,
            ms.lds_bytes,
            p.wave64,
            p.vgprs,
            vtx.len(),
            insts.len(),
            count(&|n| n == "s_sendmsg"),
            count(&|n| n.starts_with("ds_")),
            count(&|n| n == "s_barrier"),
            exp[0],
            exp[1],
            exp[2],
            count(&|n| n.starts_with("v_readlane") || n.starts_with("v_readfirstlane") || n.starts_with("v_writelane")),
            count(&|n| n.contains("dpp") || n.contains("swizzle") || n.contains("permlane") || n.starts_with("ds_bpermute") || n.starts_with("ds_permute")),
            count(&|n| (n.starts_with("buffer_store") || n.starts_with("global_store") || n.starts_with("image_store") || n.starts_with("flat_store") || n.starts_with("scratch_store"))),
            count(&|n| n.contains("atomic")),
        )
        .unwrap();
    }
}
