//! Work graph nodes of translated compute programs ([`super::node`]): a
//! node is written for every compute program on request, its `RDAT`
//! describes what its module declares, and its code is the compute
//! program's. `LARP_NODE_OUT=<dir>` writes each pair as `<name>.cs.dxil` /
//! `<name>.node.dxil` for the DXIL validator (`dxv`); with `dxil.dll`
//! (Windows) the nodes are validated in process.

use crate as ls;

#[path = "node_programs.rs"]
#[allow(dead_code)]
mod programs;

use programs::Kind;

fn cases() -> Vec<(String, Kind, [u32; 3], bool)> {
    let mut out = Vec::new();
    for (kind, name) in [(Kind::Plain, "plain"), (Kind::Lds, "lds"), (Kind::Wave, "wave")] {
        for threads in [[64, 1, 1], [8, 8, 1], [4, 4, 4], [1, 1, 1], [32, 1, 1], [256, 1, 1]] {
            for wave64 in [false, true] {
                if (kind == Kind::Lds && threads == [1, 1, 1]) || (wave64 && threads[0] < 64) {
                    continue;
                }
                let [x, y, z] = threads;
                let w = if wave64 { "_w64" } else { "" };
                out.push((format!("{name}_{x}x{y}x{z}{w}"), kind, threads, wave64));
            }
        }
    }
    out
}

fn part<'a>(container: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let c = ls::dxbc::Container::parse(container).expect("container");
    c.parts.iter().find(|p| &p.fourcc.0 == fourcc).map(|p| p.data)
}

#[test]
fn every_compute_program_has_a_node() {
    let out = std::env::var_os("LARP_NODE_OUT").map(std::path::PathBuf::from);
    for (name, kind, threads, wave64) in cases() {
        // A console wave64 program on a host of 32-lane waves: the host
        // program requires waves of 32 (the node's ranged wave size).
        let was = super::lower::TEST_HOST_WAVE32.replace(wave64.then_some(true));
        let (shader, node) = programs::translate(&programs::program(kind, threads, wave64));
        super::lower::TEST_HOST_WAVE32.set(was);
        let node = node.unwrap_or_else(|| panic!("{name}: no node"));
        assert!(part(&shader.dxil, b"PSV0").is_some(), "{name}: the compute container");
        assert!(part(&node, b"PSV0").is_none(), "{name}: a library has no PSV0");
        let rdat = part(&node, b"RDAT").unwrap_or_else(|| panic!("{name}: no RDAT"));
        assert_eq!(u32::from_le_bytes(rdat[..4].try_into().unwrap()), 0x10, "{name}: RDAT version");
        let dxil = part(&node, b"DXIL").expect("DXIL");
        assert_eq!(u32::from_le_bytes(dxil[..4].try_into().unwrap()), 6 << 16 | 0x68, "{name}: lib_6_8");
        assert_eq!(part(&shader.dxil, b"SFI0"), part(&node, b"SFI0"), "{name}: the same features");
        let psv = part(&shader.dxil, b"PSV0").unwrap();
        // PSV0 runtime info (after its size word): the minimum wave lane
        // count at byte 16.
        let lanes = u32::from_le_bytes(psv[20..24].try_into().unwrap());
        if wave64 {
            assert_eq!(lanes, 32, "{name}: a host wave size of 32");
        }
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join(format!("{name}.cs.dxil")), &shader.dxil).unwrap();
            std::fs::write(dir.join(format!("{name}.node.dxil")), &node).unwrap();
        }
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
            let mut copy = node.clone();
            v.validate(&mut copy).unwrap_or_else(|e| panic!("{name}: node validation: {e}"));
        }
    }
}

#[test]
fn nodes_are_written_only_on_request() {
    let native = programs::program(Kind::Plain, [64, 1, 1], false);
    let ((), none) = ls::emit::node::capture(|| ());
    assert!(none.is_empty());
    let (shader, node) = programs::translate(&native);
    assert!(node.is_some());
    // The compute container is the same with or without its node written.
    let p = ls::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = ls::structure::structure(&p).unwrap();
    let res = ls::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = ls::io::raise(&p, &native).unwrap();
    let alone = ls::emit::emit(&programs::no_container(), &native, &p, &st, &io, &res).unwrap();
    assert_eq!(alone.dxil, shader.dxil);
}
