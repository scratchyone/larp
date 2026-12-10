//! Switch tables on a small synthetic image: an LLVM-style relative table and an MSVC-style RVA
//! table behind a byte index table are recovered with exact lengths, both functions move with
//! fresh tables, the validator proves the result, and it rejects a corrupted new table entry and
//! a corrupted bound.

use std::collections::HashSet;

use larp_xopt::analyze::{analyze, decode};
use larp_xopt::pe::Pe;
use larp_xopt::rewrite::{Plan, rewrite};
use larp_xopt::switch::{Source, recover};
use larp_xopt::validate::validate;

const BASE: u64 = 0x1_4000_0000;
const F: u32 = 0x1000;
const G: u32 = 0x1100;
const H: u32 = 0x1180;
const T_F: u32 = 0x2000;
const IDX_G: u32 = 0x2040;
const T_G: u32 = 0x2050;
const UNWIND: u32 = 0x2100;

fn put(d: &mut [u8], at: usize, b: &[u8]) {
    d[at..at + b.len()].copy_from_slice(b);
}

fn rel32(from_next: u32, to: u32) -> [u8; 4] {
    (to as i64 - from_next as i64).to_le_bytes()[..4]
        .try_into()
        .unwrap()
}

/// `cmp rcx,3; ja default; lea rdx,[rip+T]; movsxd rax,[rdx+rcx*4]; add rax,rdx; jmp rax`, four
/// cases returning 10..13, default 0.
fn llvm_function(guard: bool) -> Vec<u8> {
    let mut c = vec![0x48, 0x83, 0xf9, 0x03];
    c.extend(if guard { [0x77, 0x28] } else { [0x90, 0x90] });
    c.extend([0x48, 0x8d, 0x15]);
    c.extend(rel32(F + 0x0d, T_F));
    c.extend([0x48, 0x63, 0x04, 0x8a, 0x48, 0x01, 0xd0, 0xff, 0xe0]);
    for k in 0..4u8 {
        c.extend([0xb8, 10 + k, 0, 0, 0, 0xc3]);
    }
    c.extend([0x31, 0xc0, 0xc3]);
    assert_eq!(c.len(), 0x31);
    c
}

/// `cmp rcx,5; ja default; lea r8,[__ImageBase]; movzx eax,byte [r8+rcx+IDX]; mov eax,[r8+rax*4+T];
/// add rax,r8; jmp rax`, three cases returning 20..22, default 0.
fn msvc_function() -> Vec<u8> {
    let mut c = vec![0x48, 0x83, 0xf9, 0x05, 0x77, 0x2f, 0x4c, 0x8d, 0x05];
    c.extend(rel32(G + 0x0d, 0));
    c.extend([0x41, 0x0f, 0xb6, 0x84, 0x08]);
    c.extend(IDX_G.to_le_bytes());
    c.extend([0x41, 0x8b, 0x84, 0x80]);
    c.extend(T_G.to_le_bytes());
    c.extend([0x4c, 0x01, 0xc0, 0xff, 0xe0]);
    for k in 0..3u8 {
        c.extend([0xb8, 20 + k, 0, 0, 0, 0xc3]);
    }
    c.extend([0x31, 0xc0, 0xc3]);
    assert_eq!(c.len(), 0x38);
    c
}

/// A PE32+ image with F, G and (when `share`) H, which takes F's table address.
fn image(guard: bool, share: bool) -> Pe {
    let mut d = vec![0u8; 0xa00];
    put(&mut d, 0, b"MZ");
    put(&mut d, 0x3c, &0x40u32.to_le_bytes());
    put(&mut d, 0x40, b"PE\0\0");
    let coff = 0x44;
    put(&mut d, coff, &0x8664u16.to_le_bytes());
    put(&mut d, coff + 2, &3u16.to_le_bytes());
    put(&mut d, coff + 16, &0xf0u16.to_le_bytes());
    put(&mut d, coff + 18, &0x22u16.to_le_bytes());
    let opt = 0x58;
    put(&mut d, opt, &0x20bu16.to_le_bytes());
    put(&mut d, opt + 16, &F.to_le_bytes());
    put(&mut d, opt + 24, &BASE.to_le_bytes());
    put(&mut d, opt + 32, &0x1000u32.to_le_bytes());
    put(&mut d, opt + 36, &0x200u32.to_le_bytes());
    put(&mut d, opt + 56, &0x4000u32.to_le_bytes());
    put(&mut d, opt + 60, &0x400u32.to_le_bytes());
    put(&mut d, opt + 108, &16u32.to_le_bytes());
    let nfun: u32 = if share { 3 } else { 2 };
    put(&mut d, opt + 112 + 3 * 8, &0x3000u32.to_le_bytes());
    put(&mut d, opt + 112 + 3 * 8 + 4, &(12 * nfun).to_le_bytes());
    let secs: [(&[u8], u32, u32, u32); 3] = [
        (b".text", 0x1000, 0x400, 0x6000_0020),
        (b".rdata", 0x2000, 0x600, 0x4000_0040),
        (b".pdata", 0x3000, 0x800, 0x4000_0040),
    ];
    for (k, (name, va, raw, chars)) in secs.iter().enumerate() {
        let h = opt + 0xf0 + 40 * k;
        put(&mut d, h, name);
        put(&mut d, h + 8, &0x200u32.to_le_bytes());
        put(&mut d, h + 12, &va.to_le_bytes());
        put(&mut d, h + 16, &0x200u32.to_le_bytes());
        put(&mut d, h + 20, &raw.to_le_bytes());
        put(&mut d, h + 36, &chars.to_le_bytes());
    }
    let text = |rva: u32| 0x400 + (rva - 0x1000) as usize;
    let rdata = |rva: u32| 0x600 + (rva - 0x2000) as usize;
    d[0x400..0x600].fill(0xcc);
    put(&mut d, text(F), &llvm_function(guard));
    put(&mut d, text(G), &msvc_function());
    for k in 0..4u32 {
        put(
            &mut d,
            rdata(T_F) + 4 * k as usize,
            &((F + 0x16 + 6 * k) as i32 - T_F as i32).to_le_bytes(),
        );
    }
    put(&mut d, rdata(IDX_G), &[0, 1, 2, 1, 0, 2]);
    for k in 0..3u32 {
        put(
            &mut d,
            rdata(T_G) + 4 * k as usize,
            &(G + 0x23 + 6 * k).to_le_bytes(),
        );
    }
    put(&mut d, rdata(UNWIND), &[1, 0, 0, 0]);
    let mut pdata = vec![(F, F + 0x31), (G, G + 0x38)];
    if share {
        let mut c = vec![0x48, 0x8d, 0x05];
        c.extend(rel32(H + 7, T_F));
        c.push(0xc3);
        put(&mut d, text(H), &c);
        pdata.push((H, H + 8));
    }
    for (k, (b, e)) in pdata.into_iter().enumerate() {
        let at = 0x800 + 12 * k;
        put(&mut d, at, &b.to_le_bytes());
        put(&mut d, at + 4, &e.to_le_bytes());
        put(&mut d, at + 8, &UNWIND.to_le_bytes());
    }
    Pe::parse(d).unwrap()
}

fn pin_of(pe: &Pe, f: u32) -> Option<&'static str> {
    let an = analyze(pe, &HashSet::new()).unwrap();
    an.funcs[an.by_begin[&f]].pin
}

/// Moves G then F; returns the new image and the new entries of F and G.
fn moved() -> (Pe, Pe, u32, u32) {
    let pe = image(true, false);
    let an = analyze(&pe, &HashSet::new()).unwrap();
    let rw = rewrite(
        &pe,
        &an,
        &Plan {
            order: vec![G, F],
            split: false,
            heat: Default::default(),
        },
    )
    .unwrap();
    let (nf, ng) = (rw.moved[&F], rw.moved[&G]);
    (pe, rw.pe, nf, ng)
}

#[test]
fn recovers_exact_tables() {
    let pe = image(true, false);
    let an = analyze(&pe, &HashSet::new()).unwrap();
    assert_eq!(an.funcs[an.by_begin[&F]].pin, None);
    assert_eq!(an.funcs[an.by_begin[&G]].pin, None);
    let f = &an.switches[&F];
    assert_eq!(f.len(), 1);
    assert_eq!(
        (f[0].table, f[0].entries, f[0].signed),
        (BASE + T_F as u64, 4, true)
    );
    assert_eq!(f[0].source, Source::Lea(BASE + F as u64 + 6));
    assert_eq!(f[0].guards, vec![BASE + F as u64]);
    assert_eq!(
        f[0].targets,
        (0..4)
            .map(|k| BASE + (F + 0x16 + 6 * k) as u64)
            .collect::<Vec<_>>()
    );
    let g = &an.switches[&G];
    assert_eq!(g.len(), 1);
    assert_eq!(
        (g[0].table, g[0].entries, g[0].signed, g[0].addend),
        (BASE + T_G as u64, 3, false, BASE)
    );
    assert_eq!(g[0].source, Source::Disp { base: BASE });
    assert_eq!(g[0].index_table, Some((BASE + IDX_G as u64, 6)));
    assert_eq!(g[0].guards, vec![BASE + G as u64 + 0x0d, BASE + G as u64]);
}

#[test]
fn unguarded_index_stays_pinned() {
    assert_eq!(
        pin_of(&image(false, false), F),
        Some("indirect jump (no switch table proven)")
    );
}

#[test]
fn shared_table_stays_pinned() {
    let pe = image(true, true);
    assert_eq!(pin_of(&pe, F), Some("switch table shared with other code"));
    assert_eq!(pin_of(&pe, G), None);
}

#[test]
fn moves_with_fresh_tables_and_validates() {
    let (old, new, nf, ng) = moved();
    let rep = validate(&old, &new).unwrap();
    assert!(rep.failures.is_empty(), "{:?}", rep.failures);
    assert_eq!(rep.moved, 2);
    // The original tables are untouched; the new ones name the new blocks.
    assert_eq!(old.bytes(0x2000, 0x200), new.bytes(0x2000, 0x200));
    for (nb, len) in [(nf, 0x31), (ng, 0x38)] {
        let insts = decode(&new, nb, nb + len).unwrap();
        let sw = recover(&new, nb, nb + len, &insts).unwrap();
        assert_eq!(sw.len(), 1);
        assert!(
            sw[0].table >= BASE + 0x4000,
            "new table {:#x} not in a new section",
            sw[0].table
        );
        assert!(
            sw[0]
                .targets
                .iter()
                .all(|&t| t >= BASE + nb as u64 && t < BASE + (nb + len) as u64)
        );
    }
}

fn new_table(new: &Pe, nb: u32, len: u32) -> u32 {
    let insts = decode(new, nb, nb + len).unwrap();
    (recover(new, nb, nb + len, &insts).unwrap()[0].table - BASE) as u32
}

fn rejects(old: &Pe, data: Vec<u8>) -> Vec<String> {
    let rep = validate(old, &Pe::parse(data).unwrap()).unwrap();
    assert!(
        !rep.failures.is_empty(),
        "validator accepted a corrupted image"
    );
    rep.failures
}

#[test]
fn rejects_corrupt_new_table_entry() {
    let (old, new, nf, ng) = moved();
    for (nb, len) in [(nf, 0x31), (ng, 0x38)] {
        let t = new_table(&new, nb, len);
        let mut bad = new.clone();
        let e = bad.bytes_mut(t + 4, 4).unwrap();
        let v = u32::from_le_bytes(e.try_into().unwrap()).wrapping_add(6);
        e.copy_from_slice(&v.to_le_bytes());
        let f = rejects(&old, bad.data);
        println!("{f:?}");
    }
}

#[test]
fn rejects_corrupt_bound() {
    let (old, new, nf, ng) = moved();
    // cmp rcx, imm8: the immediate is byte 3 of each function.
    for (nb, imm) in [(nf, 2u8), (nf, 4), (ng, 4), (ng, 6)] {
        let mut bad = new.clone();
        bad.bytes_mut(nb + 3, 1).unwrap()[0] = imm;
        let f = rejects(&old, bad.data);
        println!("{f:?}");
    }
}
