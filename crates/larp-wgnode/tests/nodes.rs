//! Work graph nodes of translated synthetic compute programs: every program
//! has one, its bitcode reads and writes back unchanged, the library is
//! `lib_6_8` with an `RDAT` and the program's features and wave size.
//! `LARP_NODE_OUT=<dir>` writes each pair as `<name>.cs.dxil` /
//! `<name>.node.dxil` for `tools/wg-exact/check-nodes.sh` (the DXIL
//! validator, and the node's code against the program's).

use larp_shader as ls;

#[path = "support/programs.rs"]
#[allow(dead_code)]
mod programs;

use programs::Kind;

fn cases() -> Vec<(String, Kind, [u32; 3], bool)> {
    let mut out = Vec::new();
    for (kind, name) in [(Kind::Plain, "plain"), (Kind::Lds, "lds"), (Kind::Wave, "wave"), (Kind::Float, "float")] {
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

/// Part `kind` of an `RDAT`.
fn rdat_part(rdat: &[u8], kind: u32) -> Option<&[u8]> {
    let word = |at: usize| u32::from_le_bytes(rdat[at..at + 4].try_into().unwrap());
    (0..word(4) as usize).map(|i| word(8 + 4 * i) as usize).find_map(|at| {
        (word(at) == kind).then(|| &rdat[at + 8..at + 8 + word(at + 4) as usize])
    })
}

#[test]
fn every_synthetic_compute_program_has_a_node() {
    // A host of 32-lane waves: console wave64 programs require waves of 32.
    ls::emit::set_host_max_wave(32);
    let out = std::env::var_os("LARP_NODE_OUT").map(std::path::PathBuf::from);
    let mut sized = false;
    for (name, kind, threads, wave64) in cases() {
        let shader = programs::translate(&programs::program(kind, threads, wave64));
        assert!(larp_wgnode::bitcode_round_trips(&shader.dxil), "{name}: the bitcode reads back as written");
        let node = larp_wgnode::node_of(&shader.dxil).unwrap_or_else(|e| panic!("{name}: no node: {e}"));
        assert!(part(&node, b"PSV0").is_none(), "{name}: a library has no PSV0");
        let rdat = part(&node, b"RDAT").unwrap_or_else(|| panic!("{name}: no RDAT"));
        assert_eq!(u32::from_le_bytes(rdat[..4].try_into().unwrap()), 0x10, "{name}: RDAT version");
        let dxil = part(&node, b"DXIL").expect("DXIL");
        assert_eq!(u32::from_le_bytes(dxil[..4].try_into().unwrap()), 6 << 16 | 0x68, "{name}: lib_6_8");
        assert_eq!(part(&shader.dxil, b"SFI0"), part(&node, b"SFI0"), "{name}: the same features");
        // PSV0 runtime info (after its size word): the minimum wave lane
        // count at byte 16, 0 for any. The node's RDAT function record
        // carries it in its twelfth word (minimum and maximum lanes).
        let psv = part(&shader.dxil, b"PSV0").unwrap();
        let lanes = u32::from_le_bytes(psv[20..24].try_into().unwrap());
        let function = rdat_part(rdat, 4).expect("function table");
        let word = u32::from_le_bytes(function[8 + 44..8 + 48].try_into().unwrap());
        assert_eq!(word & 0xFFFF, lanes | lanes << 8, "{name}: the wave size");
        sized |= lanes != 0;
        assert_eq!(larp_wgnode::node_of(&shader.dxil).unwrap(), node, "{name}: the same node every time");
        if let Some(dir) = &out {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join(format!("{name}.cs.dxil")), &shader.dxil).unwrap();
            std::fs::write(dir.join(format!("{name}.node.dxil")), &node).unwrap();
        }
    }
    assert!(sized, "a program that requires a wave size");
}

#[test]
fn what_is_not_a_compute_container_gets_no_node() {
    assert!(larp_wgnode::node_of(b"not a container").is_err());
    let shader = programs::translate(&programs::program(Kind::Plain, [64, 1, 1], false));
    let mut broken = shader.dxil.clone();
    let n = broken.len();
    broken.truncate(n - 8);
    assert!(larp_wgnode::node_of(&broken).is_err());
}

#[test]
#[ignore]
fn disassemble() {
    for kind in [Kind::Plain, Kind::Lds, Kind::Float] {
        let p = programs::program(kind, [64, 1, 1], false);
        let sh = programs::translate(&p);
        println!("== {kind:?} root_srvs {:?} root_cbvs {:?} root_uavs {:?} user_data {:?} slot_views {:?} SLOT_TABLES {} SLOT_STRIDES {} SLOT_MEMORY {}", sh.root_srvs, sh.root_cbvs, sh.root_uavs, sh.user_data, sh.slot_views, ls::emit::SLOT_TABLES, ls::emit::SLOT_STRIDES, ls::emit::SLOT_MEMORY);
        for i in ls::gfx10::decode(&p.code).unwrap() {
            println!("{}", i.text(false));
        }
    }
}
