//! split_pso_cases <created-shaders.bin> <out-dir> <ms hash>:<ps hash>,...
//! The PSO cases of the mesh program split (`emit::split_mesh_program`): per
//! pair, under windy's host settings (NVIDIA, wave32, view heap 999999,
//! title end 606782 (the host's title_end(1,000,000)), f16 RTZ, native 16-bit), `<out>/<ms>_<ps>/`:
//! - `ms.dxil`: the mesh program as the host binds it with this pixel stage
//!   (its translation, or `translate_mesh_for` when over 32 KiB of output);
//! - `ps.dxil`, `ps_quad.dxil`: the pixel stage, and its quad mask variant;
//! - `vs.dxil`, `cs.dxil`: the uncut split's vertex and index programs;
//! - `{ms,ps,ps_quad,vs,cs}.host.txt`: each `HostShader` but its code (what
//!   the host builds root signatures from);
//! - `case.json`.
//! Hashes as larp-gpu's profiles print them (blake3, first 8 bytes, big-endian).
use std::collections::HashMap;
use std::fmt::Write as _;

use larp_shader::emit::{self, HostShader};

fn hash(c: &[u8]) -> String {
    let h = blake3::hash(c);
    format!("{:016x}", u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()))
}

fn host_txt(h: &HostShader) -> String {
    let mut h = h.clone();
    let n = h.dxil.len();
    h.dxil.clear();
    format!("{h:#?}\n(dxil: {n} bytes, in the .dxil file)\n")
}

fn list(v: &[u8]) -> String {
    format!("[{}]", v.iter().map(u8::to_string).collect::<Vec<_>>().join(","))
}

fn bindings(h: &HostShader) -> String {
    format!(
        "{{\"user_data\":{},\"samplers\":{},\"static_samplers\":{},\"root_cbvs\":{},\"root_srvs\":{},\"root_uavs\":{},\"root_indexed_views\":{}}}",
        h.user_data.len(),
        h.samplers.len(),
        h.static_samplers.len(),
        list(&h.root_cbvs),
        list(&h.root_srvs),
        list(&h.root_uavs),
        h.root_indexed_views.len()
    )
}

fn q(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    emit::set_host_max_wave(32);
    emit::set_host_hw_f16_rtz(true);
    emit::set_host_native16(true);
    emit::set_host_nvidia(true);
    emit::set_view_heap_limit(999_999);
    emit::set_view_title_limit(606_782);
    larp_shader::emit::set_split_debug(std::env::var_os("LARP_SPLIT_DEBUG").is_some());
    let by_hash: HashMap<String, usize> = cs.iter().enumerate().map(|(i, c)| (hash(c), i)).collect();
    let out = std::path::Path::new(&a[2]);
    for pair in a[3].split(',') {
        let (mh, ph) = pair.split_once(':').expect("<ms>:<ps>");
        let (Some(&mi), Some(&pi)) = (by_hash.get(mh), by_hash.get(ph)) else {
            println!("{pair}: not in the corpus");
            continue;
        };
        let dir = out.join(format!("{mh}_{ph}"));
        std::fs::create_dir_all(&dir).unwrap();
        let w = |name: &str, h: &HostShader| {
            std::fs::write(dir.join(format!("{name}.dxil")), &h.dxil).unwrap();
            std::fs::write(dir.join(format!("{name}.host.txt")), host_txt(h)).unwrap();
        };
        let mut j = String::new();
        let _ = write!(j, "{{\n  \"ms_hash\":{},\"ps_hash\":{},\"ms_index\":{mi},\"ps_index\":{pi},\n", q(mh), q(ph));
        let (ms, ps) = match (emit::translate(cs[mi]), emit::translate(cs[pi])) {
            (Ok(m), Ok(p)) => (m, p),
            (m, p) => {
                println!("{pair}: does not translate: {:?} {:?}", m.err(), p.err());
                continue;
            }
        };
        w("ps", &ps);
        let quad = emit::translate_quad_masked(cs[pi]).ok();
        if let Some(qh) = &quad {
            w("ps_quad", qh);
        }
        let over = emit::mesh_outputs_over_limit(&ms.dxil);
        let ms_bound = if over {
            emit::translate_mesh_for(cs[mi], Some(&ps.dxil)).unwrap_or_else(|_| ms.clone())
        } else {
            ms.clone()
        };
        w("ms", &ms_bound);
        let compat = emit::split_pixel_compatible(&ms.dxil, &ps.dxil).map_or_else(|e| e.to_string(), |()| "ok".into());
        let split = emit::split_mesh_program(cs[mi]);
        let _ = write!(
            j,
            "  \"ms_over_limit\":{over},\"pixel_compatible\":{},\"ps_quad\":{},\n",
            q(&compat),
            quad.is_some()
        );
        match &split {
            Ok((_, sp)) => {
                w("vs", &sp.vs);
                w("cs", &sp.index_cs);
                let _ = write!(
                    j,
                    "  \"split\":\"ok\",\"lanes\":{},\"max_prims\":{},\"index_slot\":{},\"index_space\":{},\n",
                    sp.lanes,
                    sp.max_prims,
                    emit::SPLIT_INDEX_SLOT,
                    emit::SPLIT_INDEX_SPACE
                );
                let _ = write!(
                    j,
                    "  \"draw\":{{\"topology\":\"TRIANGLELIST\",\"index_format\":\"R32_UINT\",\"index_count_per_group\":{},\"index_bytes_per_group\":{},\"vs_input_layout\":\"none (SV_VertexID only)\"}},\n",
                    sp.max_prims * 3,
                    sp.max_prims * 12
                );
                let _ = write!(j, "  \"bindings\":{{\n    \"ms\":{},\n    \"vs\":{},\n    \"cs\":{},\n", bindings(&ms_bound), bindings(&sp.vs), bindings(&sp.index_cs));
            }
            Err(e) => {
                let _ = write!(j, "  \"split\":{},\n  \"bindings\":{{\n    \"ms\":{},\n", q(&e.to_string()), bindings(&ms_bound));
            }
        }
        let _ = write!(j, "    \"ps\":{}\n  }},\n", bindings(&ps));
        let _ = write!(
            j,
            "  \"pso\":{{\"control\":[\"ms.dxil\",\"ps.dxil\"],\"split\":[\"vs.dxil\",\"ps.dxil\"],\"index_cs\":\"cs.dxil\",\"root_visibility\":{{\"ms\":\"MESH\",\"vs\":\"VERTEX\",\"ps\":\"PIXEL\",\"cs\":\"ALL\"}}}}\n}}\n"
        );
        std::fs::write(dir.join("case.json"), j).unwrap();
        println!("{pair}: {} ({compat})", split.as_ref().map_or_else(|e| e.to_string(), |_| "split".into()));
    }
}
