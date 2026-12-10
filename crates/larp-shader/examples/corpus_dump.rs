//! corpus_dump <created-shaders.bin> <out-dir>
//!
//! Decodes every program in a created-shaders.bin with the gfx10 decoder and writes
//! tab-separated tables for corpusq: programs.tsv, insts.tsv, resources.tsv.
//! Empty cells are `\N`. Container hash = first 16 hex of blake3(container), as larp logs it.
use larp_shader::gfx10::{self, Dpp, Fields, Operand};
use larp_shader::native::StageIo;
use std::fmt::Write as _;
use std::io::{BufWriter, Write};

const N: &str = "\\N";

fn scalar_name(code: u8, dwords: u8) -> String {
    let base = match code {
        106 if dwords == 2 => return "vcc".into(),
        126 if dwords == 2 => return "exec".into(),
        106 => return "vcc_lo".into(),
        107 => return "vcc_hi".into(),
        124 => return "m0".into(),
        125 => return "null".into(),
        126 => return "exec_lo".into(),
        127 => return "exec_hi".into(),
        108..=123 => format!("ttmp{}", code - 108),
        _ => format!("s{code}"),
    };
    if dwords <= 1 {
        base
    } else if (108..=123).contains(&code) {
        format!("ttmp[{}:{}]", code - 108, code - 108 + dwords - 1)
    } else {
        format!("s[{}:{}]", code, code + dwords - 1)
    }
}

fn opnd(o: &Operand) -> String {
    match *o {
        Operand::Scalar { code, dwords } => scalar_name(code, dwords),
        Operand::Vector { reg, dwords } if dwords <= 1 => format!("v{reg}"),
        Operand::Vector { reg, dwords } => format!("v[{}:{}]", reg, reg as u16 + dwords as u16 - 1),
        Operand::Const(c) => match c {
            128..=192 => format!("{}", c as i32 - 128),
            193..=208 => format!("{}", 192 - c as i32),
            240 => "0.5".into(),
            241 => "-0.5".into(),
            242 => "1.0".into(),
            243 => "-1.0".into(),
            244 => "2.0".into(),
            245 => "-2.0".into(),
            246 => "4.0".into(),
            247 => "-4.0".into(),
            248 => "inv2pi".into(),
            251 => "vccz".into(),
            252 => "execz".into(),
            253 => "scc".into(),
            254 => "lds_direct".into(),
            _ => format!("const{c}"),
        },
        Operand::Literal(v) => format!("0x{v:x}"),
        Operand::Attr { index, chan, high } => {
            format!("attr{}.{}{}", index, ["x", "y", "z", "w"][chan as usize & 3], if high { ".hi" } else { "" })
        }
    }
}

/// Integer value of an inline integer constant or literal.
fn imm(o: &Operand) -> Option<i64> {
    match *o {
        Operand::Const(c @ 128..=192) => Some(c as i64 - 128),
        Operand::Const(c @ 193..=208) => Some(192 - c as i64),
        Operand::Literal(v) => Some(v as i64),
        _ => None,
    }
}

fn kind(o: &Operand) -> &'static str {
    match o {
        Operand::Scalar { code: 125, .. } => "null",
        Operand::Scalar { code: 106 | 107, .. } => "vcc",
        Operand::Scalar { code: 126 | 127, .. } => "exec",
        Operand::Scalar { code: 124, .. } => "m0",
        Operand::Scalar { code: 108..=123, .. } => "ttmp",
        Operand::Scalar { .. } => "sgpr",
        Operand::Vector { .. } => "vgpr",
        Operand::Const(128..=208) => "int",
        Operand::Const(240..=248) => "float",
        Operand::Const(_) => "special",
        Operand::Literal(_) => "lit",
        Operand::Attr { .. } => "attr",
    }
}

fn touches(o: &Option<Operand>, lo: u8) -> bool {
    matches!(o, Some(Operand::Scalar { code, dwords }) if *code <= lo + 1 && *code + dwords.max(&1) > lo)
}

const DIMS: [&str; 8] = ["1d", "2d", "3d", "cube", "1d_array", "2d_array", "2d_msaa", "2d_msaa_array"];

fn b(v: bool) -> &'static str {
    if v { "1" } else { "0" }
}

fn opt<T: ToString>(v: Option<T>) -> String {
    v.map_or(N.to_string(), |x| x.to_string())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&a[1]).expect("read corpus");
    let out = std::path::Path::new(&a[2]);
    std::fs::create_dir_all(out).unwrap();
    assert!(data.starts_with(b"VICPSHD1"), "not a created-shaders.bin");
    let mut progs = BufWriter::new(std::fs::File::create(out.join("programs.tsv")).unwrap());
    let mut insts = BufWriter::new(std::fs::File::create(out.join("insts.tsv")).unwrap());
    let mut res = BufWriter::new(std::fs::File::create(out.join("resources.tsv")).unwrap());
    let mut at = 8;
    let mut ci = 0usize;
    let mut pid = 0usize;
    let mut fails = 0usize;
    while at + 4 <= data.len() {
        let n = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        if at + n > data.len() {
            eprintln!("truncated container {ci} at {at}");
            break;
        }
        let c = &data[at..at + n];
        at += n;
        let hash = blake3::hash(c).to_hex()[..16].to_string();
        let parsed = larp_shader::Container::parse(c)
            .ok()
            .and_then(|cont| cont.part(larp_shader::FourCC::DXIL).map(|p| larp_shader::native::native_programs(p.data)));
        let list = match parsed {
            Some(Ok(l)) => l,
            other => {
                let why = match other {
                    Some(Err(e)) => format!("{e}"),
                    _ => "no container/DXIL part".into(),
                };
                writeln!(progs, "{pid}\t{ci}\t0\t{hash}\t{n}\t{N}\t{N}\t{N}\t{N}\t0\t{}\t{N}\t{N}", why.replace(['\t', '\n'], " ")).unwrap();
                pid += 1;
                ci += 1;
                fails += 1;
                continue;
            }
        };
        for (sub, p) in list.iter().enumerate() {
            let stage = format!("{:?}", p.stage).to_lowercase();
            let decoded = gfx10::decode(&p.code);
            let (ninst, err) = match &decoded {
                Ok(v) => (v.len(), N.to_string()),
                Err(e) => (0, format!("{e}").replace(['\t', '\n'], " ")),
            };
            let (dbc, inaddr) = match &p.io {
                StageIo::Ps { db_shader_control, input_addr, .. } => (db_shader_control.to_string(), input_addr.to_string()),
                _ => (N.to_string(), N.to_string()),
            };
            writeln!(
                progs,
                "{pid}\t{ci}\t{sub}\t{hash}\t{n}\t{stage}\t{}\t{}\t{}\t{ninst}\t{err}\t{dbc}\t{inaddr}",
                b(p.wave64),
                p.vgprs,
                p.code.len()
            )
            .unwrap();
            for r in &p.used {
                writeln!(
                    res,
                    "{pid}\tused\t{:?}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}",
                    r.kind, r.root, r.table_offset_dwords, r.lower_bound, r.stride, r.dwords, r.user_data, r.slot
                )
                .unwrap();
            }
            for r in &p.layout {
                writeln!(
                    res,
                    "{pid}\tlayout\t{N}\t{:?}\t{}\t{}\t{N}\t{}\t{}\t{}",
                    r.root, r.table_offset_dwords, r.base_register, r.sgprs, r.user_data, r.slot
                )
                .unwrap();
            }
            let Ok(list) = decoded else {
                fails += 1;
                pid += 1;
                continue;
            };
            let mut line = String::with_capacity(512);
            for (idx, i) in list.iter().enumerate() {
                line.clear();
                let name = i.name().unwrap_or("?");
                let f = i.fields(p.wave64);
                let mut dst: Option<Operand> = None;
                let mut srcs: Vec<Operand> = Vec::new();
                let mut c = Cols::default();
                match &f {
                    Fields::Sop { dst: d, src, imm: k } => {
                        dst = *d;
                        srcs = src.clone();
                        c.imm = k.map(|v| v as i64);
                    }
                    Fields::Sopp { imm: k } => c.imm = Some(*k as i64),
                    Fields::Smem { data, base, offset, soffset, cache } => {
                        dst = *data;
                        srcs = vec![*base];
                        c.offset = Some(*offset as i64);
                        c.soffset = Some(*soffset);
                        c.cache = Some(*cache);
                    }
                    Fields::Valu(v) => {
                        dst = v.dst;
                        srcs = v.src.clone();
                        c.carry = v.carry;
                        c.neg = Some(v.neg);
                        c.abs = Some(v.abs);
                        c.neg_hi = Some(v.neg_hi);
                        c.opsel = Some(v.opsel);
                        c.opsel_hi = Some(v.opsel_hi);
                        c.clamp = Some(v.clamp);
                        c.omod = Some(v.omod);
                        c.sdwa = v.sdwa.map(|s| format!("dst_sel={} dst_unused={} src_sel={},{} sext={}", s.dst_sel, s.dst_unused, s.src_sel[0], s.src_sel[1], s.sext));
                        c.dpp = v.dpp.map(|d| match d {
                            Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => format!("row ctrl=0x{ctrl:x} row_mask=0x{row_mask:x} bank_mask=0x{bank_mask:x} bound_ctrl={} fi={}", b(bound_ctrl), b(fi)),
                            Dpp::Lanes { sel, fi } => format!("dpp8 sel=0x{sel:x} fi={}", b(fi)),
                        });
                    }
                    Fields::Vintrp { dst: d, src, attr } => {
                        dst = Some(*d);
                        srcs = vec![*src, *attr];
                    }
                    Fields::Ds { dst: d, addr, data, offset0, offset1, gds } => {
                        dst = *d;
                        srcs = addr.iter().copied().chain(data.iter().copied()).collect();
                        c.offset = Some(((*offset1 as i64) << 8) | *offset0 as i64);
                        c.offset0 = Some(*offset0);
                        c.offset1 = Some(*offset1);
                        c.gds = Some(*gds);
                    }
                    Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, cache } => {
                        let store = name.contains("store") || name.contains("atomic");
                        if store { srcs = data.iter().copied().collect(); } else { dst = *data; }
                        c.addr = Some(*addr);
                        c.rsrc = Some(*rsrc);
                        c.soffset = Some(*soffset);
                        c.offset = Some(*offset as i64);
                        c.offen = Some(*offen);
                        c.idxen = Some(*idxen);
                        c.format = *format;
                        c.lds = Some(*lds);
                        c.tfe = Some(*tfe);
                        c.cache = Some(*cache);
                    }
                    Fields::Image { data, addr, rsrc, sampler, dmask, dim, unorm, r128, a16, d16, tfe, lwe, cache } => {
                        let store = name.contains("store") || name.contains("atomic");
                        if store { srcs = vec![*data]; } else { dst = Some(*data); }
                        c.addr_list = Some(addr.iter().map(opnd).collect::<Vec<_>>().join(","));
                        c.rsrc = Some(*rsrc);
                        c.sampler = *sampler;
                        c.dmask = Some(*dmask);
                        c.dim = Some(DIMS[*dim as usize & 7]);
                        c.unorm = Some(*unorm);
                        c.r128 = Some(*r128);
                        c.a16 = Some(*a16);
                        c.d16 = Some(*d16);
                        c.tfe = Some(*tfe);
                        c.lwe = Some(*lwe);
                        c.cache = Some(*cache);
                    }
                    Fields::Flat { dst: d, addr, data, saddr, offset, lds, cache } => {
                        dst = *d;
                        srcs = data.iter().copied().collect();
                        c.addr = *addr;
                        c.saddr = *saddr;
                        c.offset = Some(*offset as i64);
                        c.lds = Some(*lds);
                        c.cache = Some(*cache);
                    }
                    Fields::Exp { target, src, compr, done, vm } => {
                        c.target = Some(*target);
                        c.en = Some(src.iter().enumerate().fold(0u8, |m, (k, s)| m | ((s.is_some() as u8) << k)));
                        srcs = src.iter().flatten().copied().collect();
                        c.compr = Some(*compr);
                        c.done = Some(*done);
                        c.vm = Some(*vm);
                    }
                }
                // hwreg fields of s_setreg/s_getreg (SOPK simm16).
                let (mut hw_id, mut hw_off, mut hw_size, mut setval) = (None, None, None, None);
                if name.starts_with("s_setreg") || name.starts_with("s_getreg") {
                    if let Some(h) = c.imm {
                        hw_id = Some(h & 0x3f);
                        hw_off = Some((h >> 6) & 0x1f);
                        hw_size = Some(((h >> 11) & 0x1f) + 1);
                    }
                    if name == "s_setreg_imm32_b32" {
                        setval = i.words.get(1).map(|v| *v as i64);
                    }
                }
                let wr_vcc = touches(&dst, 106) || touches(&c.carry, 106);
                let wr_exec = touches(&dst, 126) || name.contains("saveexec") || name.starts_with("v_cmpx");
                let wr_scc = matches!(i.encoding, gfx10::Encoding::Sopc) || (matches!(i.encoding, gfx10::Encoding::Sop1 | gfx10::Encoding::Sop2 | gfx10::Encoding::Sopk) && !name.starts_with("s_mov") && !name.starts_with("s_cmov") && !name.starts_with("s_getpc") && !name.starts_with("s_setpc") && !name.starts_with("s_swappc") && !name.starts_with("s_movk") && !name.starts_with("s_setreg") && !name.starts_with("s_getreg"));
                let rd_vcc = srcs.iter().any(|o| touches(&Some(*o), 106) || matches!(o, Operand::Const(251))) || name.contains("vccz") || name.contains("vccnz");
                let rd_exec = srcs.iter().any(|o| touches(&Some(*o), 126) || matches!(o, Operand::Const(252))) || name.contains("saveexec") || name.contains("execz");
                let s = |k: usize| srcs.get(k).map_or(N.to_string(), opnd);
                let sk = |k: usize| srcs.get(k).map_or(N, kind);
                let si = |k: usize| opt(srcs.get(k).and_then(imm));
                let text = i.text(p.wave64).replace(['\t', '\n'], " ");
                let words = i.words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ");
                let ca = c.cache.unwrap_or_default();
                let hc = c.cache.is_some();
                let _ = write!(
                    line,
                    "{pid}\t{idx}\t{}\t{:?}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                    i.offset,
                    i.encoding,
                    i.opcode,
                    i.words.len(),
                    dst.as_ref().map_or(N.to_string(), opnd),
                    dst.as_ref().map_or(N, kind),
                    s(0), sk(0), si(0),
                    s(1), sk(1), si(1),
                    s(2), sk(2), si(2),
                    s(3),
                    srcs.len(),
                    c.carry.as_ref().map_or(N.to_string(), opnd),
                    opt(c.imm),
                    opt(c.neg), opt(c.abs), opt(c.neg_hi), opt(c.opsel), opt(c.opsel_hi),
                    opt(c.clamp.map(b)), opt(c.omod),
                    c.sdwa.as_deref().unwrap_or(N), c.dpp.as_deref().unwrap_or(N),
                    opt(c.offset), opt(c.offset0), opt(c.offset1), opt(c.gds.map(b)),
                    c.soffset.as_ref().map_or(N.to_string(), opnd), c.soffset.as_ref().map_or(N, kind),
                    c.addr.as_ref().map_or(c.addr_list.clone().unwrap_or(N.to_string()), opnd),
                    c.rsrc.as_ref().map_or(N.to_string(), opnd), c.saddr.as_ref().map_or(N.to_string(), opnd),
                    c.sampler.as_ref().map_or(N.to_string(), opnd),
                    opt(c.offen.map(b)), opt(c.idxen.map(b)), opt(c.format), opt(c.lds.map(b)), opt(c.tfe.map(b)),
                    opt(c.dmask), c.dim.unwrap_or(N), opt(c.unorm.map(b)), opt(c.r128.map(b)), opt(c.a16.map(b)), opt(c.d16.map(b)), opt(c.lwe.map(b)),
                    if hc { b(ca.glc) } else { N }, if hc { b(ca.slc) } else { N }, if hc { b(ca.dlc) } else { N },
                    opt(c.target), opt(c.en), opt(c.compr.map(b)), opt(c.done.map(b)), opt(c.vm.map(b)),
                    opt(hw_id), opt(hw_off), opt(hw_size), opt(setval),
                    b(wr_vcc), b(wr_exec), b(wr_scc), b(rd_vcc), b(rd_exec),
                    text,
                );
                let _ = words;
                insts.write_all(line.as_bytes()).unwrap();
            }
            pid += 1;
        }
        ci += 1;
    }
    eprintln!("containers {ci} programs {pid} failures {fails}");
}

#[derive(Default)]
struct Cols {
    imm: Option<i64>,
    carry: Option<Operand>,
    neg: Option<u8>,
    abs: Option<u8>,
    neg_hi: Option<u8>,
    opsel: Option<u8>,
    opsel_hi: Option<u8>,
    clamp: Option<bool>,
    omod: Option<u8>,
    sdwa: Option<String>,
    dpp: Option<String>,
    offset: Option<i64>,
    offset0: Option<u8>,
    offset1: Option<u8>,
    gds: Option<bool>,
    soffset: Option<Operand>,
    addr: Option<Operand>,
    addr_list: Option<String>,
    rsrc: Option<Operand>,
    saddr: Option<Operand>,
    sampler: Option<Operand>,
    offen: Option<bool>,
    idxen: Option<bool>,
    format: Option<u8>,
    lds: Option<bool>,
    tfe: Option<bool>,
    dmask: Option<u8>,
    dim: Option<&'static str>,
    unorm: Option<bool>,
    r128: Option<bool>,
    a16: Option<bool>,
    d16: Option<bool>,
    lwe: Option<bool>,
    cache: Option<gfx10::Cache>,
    target: Option<u8>,
    en: Option<u8>,
    compr: Option<bool>,
    done: Option<bool>,
    vm: Option<bool>,
}
