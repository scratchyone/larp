// SPDX-License-Identifier: GPL-3.0-or-later
//! Shape statistics of console programs: what the generator matches.
//!
//! A [`Profile`] is a flat table of counters keyed by `/`-separated paths
//! (`op/cs/v_add_f32`, `cfg/loop_depth/2`, ...). It is measured on the
//! user's own programs ([`measure`]) and written as text, one `key\tcount`
//! per line, so the generator can follow any title's mix without the title's
//! code or data ever leaving the user's machine. Only counts are kept.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use larp_shader::gfx10::{Dpp, Encoding, Fields, Operand};
use larp_shader::ir::{self, Exit};
use larp_shader::native::StageIo;
use larp_shader::{Container, FourCC, NativeProgram, native_programs, structure};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Profile {
    pub counts: BTreeMap<String, u64>,
}

impl Profile {
    pub fn add(&mut self, key: impl Into<String>, n: u64) {
        *self.counts.entry(key.into()).or_default() += n;
    }

    pub fn get(&self, key: &str) -> u64 {
        self.counts.get(key).copied().unwrap_or(0)
    }

    /// Every `(rest, count)` under `prefix/`.
    pub fn under<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = (&'a str, u64)> + 'a {
        let start = format!("{prefix}/");
        self.counts
            .range(start.clone()..)
            .take_while(move |(k, _)| k.starts_with(&start))
            .map(move |(k, v)| (&k[prefix.len() + 1..], *v))
    }

    pub fn merge(&mut self, other: &Profile) {
        for (k, v) in &other.counts {
            self.add(k.clone(), *v);
        }
    }

    pub fn to_text(&self) -> String {
        let mut s = String::new();
        for (k, v) in &self.counts {
            let _ = writeln!(s, "{k}\t{v}");
        }
        s
    }

    pub fn from_text(text: &str) -> Profile {
        let mut p = Profile::default();
        for line in text.lines() {
            if let Some((k, v)) = line.split_once('\t') {
                if let Ok(v) = v.trim().parse() {
                    p.add(k, v);
                }
            }
        }
        p
    }
}

/// Power-of-two bucket of `n`: 0, 1, 2, 4, 8, ...
pub fn bucket(n: u64) -> u64 {
    if n == 0 {
        0
    } else {
        1 << (63 - n.leading_zeros())
    }
}

pub fn stage_name(p: &NativeProgram) -> &'static str {
    use larp_shader::HwStage::*;
    match p.stage {
        Ls => "ls",
        Hs => "hs",
        Es => "es",
        Gs => "gs",
        Vs => "vs",
        Ps => "ps",
        Ms => "ms",
        Cs => "cs",
    }
}

/// The native programs of a console container.
pub fn programs_of(container: &[u8]) -> Result<Vec<NativeProgram>, String> {
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let part = c.part(FourCC::DXIL).ok_or("no DXIL part")?;
    native_programs(part.data).map_err(|e| e.to_string())
}

/// Counters of one container (all of its native programs).
pub fn measure(container: &[u8]) -> Profile {
    let mut p = Profile::default();
    match programs_of(container) {
        Err(e) => p.add(format!("error/container/{}", short(&e)), 1),
        Ok(list) => {
            p.add(format!("container/programs/{}", list.len()), 1);
            for prog in &list {
                measure_program(prog, &mut p);
            }
        }
    }
    p
}

fn short(e: &str) -> String {
    e.split(':')
        .next_back()
        .unwrap_or(e)
        .trim()
        .replace(['\t', '\n', '/'], " ")
}

pub fn measure_program(prog: &NativeProgram, p: &mut Profile) {
    let st = stage_name(prog);
    p.add(format!("stage/{st}"), 1);
    p.add(
        format!("wave/{st}/{}", if prog.wave64 { 64 } else { 32 }),
        1,
    );
    p.add(format!("vgprs/{st}/{}", bucket(prog.vgprs.into())), 1);
    for l in &prog.layout {
        p.add(format!("root/{st}/{:?}", l.root), 1);
        p.add(format!("root_sgprs/{:?}/{}", l.root, l.sgprs), 1);
    }
    p.add(format!("root_count/{st}/{}", prog.layout.len()), 1);
    for u in &prog.used {
        p.add(
            format!("used/{st}/{:?}/{:?}/{}", u.kind, u.root, u.dwords),
            1,
        );
        if u.stride != 0 {
            p.add(format!("used_stride/{}", u.stride), 1);
        }
    }
    p.add(
        format!("used_count/{st}/{}", bucket(prog.used.len() as u64)),
        1,
    );
    measure_io(st, &prog.io, p);

    let code = prog.patched_code();
    let insts = match larp_shader::gfx10::decode(&code) {
        Ok(i) => i,
        Err(e) => {
            p.add(format!("error/decode/{}", short(&e.to_string())), 1);
            return;
        }
    };
    p.add(format!("size/{st}/{}", bucket(insts.len() as u64)), 1);
    p.add(format!("insts/{st}"), insts.len() as u64);
    for i in &insts {
        let name = i.name().unwrap_or("?");
        p.add(format!("op/{st}/{name}"), 1);
        p.add(format!("enc/{st}/{:?}", i.encoding), 1);
        measure_fields(name, i.encoding, &i.fields(prog.wave64), p);
    }
    for w in insts.windows(2) {
        let (a, b) = (
            class(w[0].name().unwrap_or("?")),
            class(w[1].name().unwrap_or("?")),
        );
        p.add(format!("pair/{a}/{b}"), 1);
    }

    match ir::build(&code, prog.wave64, prog.vgprs) {
        Err(e) => p.add(format!("error/ir/{}", short(&e.to_string())), 1),
        Ok(prog_ir) => {
            measure_cfg(st, &prog_ir, p);
            match structure::structure(&prog_ir) {
                Ok(_) => p.add(format!("structure/{st}/ok"), 1),
                Err(e) => p.add(format!("structure/{st}/{}", short(&e.to_string())), 1),
            }
        }
    }
}

/// A coarse opcode class, for sequence statistics.
pub fn class(name: &str) -> &'static str {
    let pre = |s: &str| name.starts_with(s);
    if pre("s_cbranch") || pre("s_branch") || pre("s_setpc") || pre("s_endpgm") {
        "branch"
    } else if pre("s_waitcnt")
        || pre("s_nop")
        || pre("s_barrier")
        || pre("s_sleep")
        || pre("s_inst_prefetch")
    {
        "sync"
    } else if pre("s_load") || pre("s_buffer_load") || pre("s_store") || pre("s_buffer_store") {
        "smem"
    } else if name.contains("saveexec") || name.contains("exec") {
        "exec"
    } else if pre("s_") {
        "salu"
    } else if pre("v_cmp") || pre("v_cmpx") {
        "vcmp"
    } else if pre("v_readlane") || pre("v_readfirstlane") || pre("v_writelane") || pre("v_permlane")
    {
        "lane"
    } else if pre("v_interp") {
        "interp"
    } else if pre("v_") {
        "valu"
    } else if pre("ds_") {
        "ds"
    } else if pre("buffer_") || pre("tbuffer_") {
        "buffer"
    } else if pre("image_") {
        "image"
    } else if pre("global_") || pre("flat_") || pre("scratch_") {
        "flat"
    } else if pre("exp") {
        "exp"
    } else {
        "other"
    }
}

fn operand_kind(o: &Operand) -> String {
    match *o {
        Operand::Scalar { code, dwords } => {
            let k = match code {
                0..=105 => "sgpr",
                106 | 107 => "vcc",
                108..=123 => "ttmp",
                124 => "m0",
                125 => "null",
                126 | 127 => "exec",
                _ => "special",
            };
            format!("{k}{dwords}")
        }
        Operand::Vector { dwords, .. } => format!("vgpr{dwords}"),
        Operand::Const(_) => "const".into(),
        Operand::Literal(_) => "literal".into(),
        Operand::Attr { .. } => "attr".into(),
    }
}

fn measure_fields(name: &str, enc: Encoding, f: &Fields, p: &mut Profile) {
    match f {
        Fields::Sop { dst, src, .. } => {
            for o in src {
                p.add(format!("operand/salu/{}", operand_kind(o)), 1);
            }
            if let Some(Operand::Scalar {
                code: 126 | 127, ..
            }) = dst
            {
                p.add(format!("exec_write/{name}"), 1);
            }
        }
        Fields::Sopp { .. } => {}
        Fields::Smem {
            offset,
            soffset,
            cache,
            ..
        } => {
            p.add(
                format!("smem/offset/{}", if *offset != 0 { "imm" } else { "zero" }),
                1,
            );
            p.add(format!("smem/soffset/{}", operand_kind(soffset)), 1);
            if cache.glc {
                p.add("smem/glc", 1);
            }
        }
        Fields::Valu(v) => {
            for o in &v.src {
                p.add(format!("operand/valu/{}", operand_kind(o)), 1);
            }
            if let Some(d) = &v.dst {
                if matches!(d, Operand::Scalar { code: 0..=105, .. }) && name.starts_with("v_cmp") {
                    p.add("wave/ballot_to_sgpr", 1);
                }
                if matches!(
                    d,
                    Operand::Scalar {
                        code: 126 | 127,
                        ..
                    }
                ) {
                    p.add(format!("exec_write/{name}"), 1);
                }
            }
            if v.carry.is_some() {
                p.add("valu/carry", 1);
            }
            if v.neg != 0 {
                p.add("mod/neg", 1);
            }
            if v.abs != 0 {
                p.add("mod/abs", 1);
            }
            if v.clamp {
                p.add("mod/clamp", 1);
            }
            if v.omod != 0 {
                p.add(format!("mod/omod/{}", v.omod), 1);
            }
            if v.opsel != 0 {
                p.add("mod/opsel", 1);
            }
            if enc == Encoding::Vop3p {
                p.add(format!("mod/vop3p_opsel_hi/{}", v.opsel_hi), 1);
                if v.neg_hi != 0 {
                    p.add("mod/neg_hi", 1);
                }
            }
            if let Some(s) = &v.sdwa {
                p.add(format!("sdwa/src_sel/{}", s.src_sel[0]), 1);
                p.add(format!("sdwa/dst_sel/{}", s.dst_sel), 1);
            }
            match &v.dpp {
                Some(Dpp::Row { ctrl, .. }) => p.add(format!("dpp/row/{}", dpp_class(*ctrl)), 1),
                Some(Dpp::Lanes { .. }) => p.add("dpp/dpp8", 1),
                None => {}
            }
        }
        Fields::Vintrp { .. } => {}
        Fields::Ds {
            offset0,
            offset1,
            gds,
            data,
            ..
        } => {
            p.add(
                format!(
                    "ds/offset/{}",
                    if *offset0 != 0 || *offset1 != 0 {
                        "imm"
                    } else {
                        "zero"
                    }
                ),
                1,
            );
            p.add(format!("ds/data/{}", data.len()), 1);
            if *gds {
                p.add("ds/gds", 1);
            }
        }
        Fields::Buffer {
            offen,
            idxen,
            format,
            lds,
            tfe,
            cache,
            soffset,
            offset,
            ..
        } => {
            p.add(
                format!(
                    "buffer/addr/{}{}",
                    if *idxen { "idx" } else { "" },
                    if *offen { "off" } else { "" }
                ),
                1,
            );
            if let Some(fmt) = format {
                p.add(format!("buffer/format/{fmt}"), 1);
            }
            p.add(format!("buffer/soffset/{}", operand_kind(soffset)), 1);
            p.add(
                format!(
                    "buffer/imm_offset/{}",
                    if *offset != 0 { "yes" } else { "no" }
                ),
                1,
            );
            for (b, k) in [
                (*lds, "lds"),
                (*tfe, "tfe"),
                (cache.glc, "glc"),
                (cache.slc, "slc"),
                (cache.dlc, "dlc"),
            ] {
                if b {
                    p.add(format!("buffer/{k}"), 1);
                }
            }
        }
        Fields::Image {
            addr,
            sampler,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            cache,
            r128,
            ..
        } => {
            p.add(format!("image/dim/{dim}"), 1);
            p.add(format!("image/dmask/{dmask:x}"), 1);
            p.add(format!("image/addr_regs/{}", addr.len()), 1);
            p.add(format!("image/sampler/{}", sampler.is_some()), 1);
            for (b, k) in [
                (*unorm, "unorm"),
                (*a16, "a16"),
                (*d16, "d16"),
                (*tfe, "tfe"),
                (*lwe, "lwe"),
                (*r128, "r128"),
                (cache.glc, "glc"),
                (cache.slc, "slc"),
            ] {
                if b {
                    p.add(format!("image/{k}"), 1);
                }
            }
        }
        Fields::Flat { saddr, offset, .. } => {
            p.add(format!("flat/saddr/{}", saddr.is_some()), 1);
            p.add(
                format!(
                    "flat/imm_offset/{}",
                    if *offset != 0 { "yes" } else { "no" }
                ),
                1,
            );
        }
        Fields::Exp {
            target,
            compr,
            done,
            vm,
            src,
        } => {
            let t = match target {
                0..=7 => "mrt".to_string(),
                8 => "mrtz".into(),
                9 => "null".into(),
                12..=16 => "pos".into(),
                20 => "prim".into(),
                32..=63 => "param".into(),
                x => format!("t{x}"),
            };
            p.add(format!("exp/target/{t}"), 1);
            p.add(
                format!(
                    "exp/channels/{}",
                    src.iter().filter(|s| s.is_some()).count()
                ),
                1,
            );
            for (b, k) in [(*compr, "compr"), (*done, "done"), (*vm, "vm")] {
                if b {
                    p.add(format!("exp/{k}"), 1);
                }
            }
        }
    }
}

fn dpp_class(ctrl: u16) -> &'static str {
    match ctrl {
        0x000..=0x0ff => "quad_perm",
        0x101..=0x10f => "row_shl",
        0x111..=0x11f => "row_shr",
        0x121..=0x12f => "row_ror",
        0x140 => "row_mirror",
        0x141 => "row_half_mirror",
        0x150..=0x15f => "row_share",
        0x160..=0x16f => "row_xmask",
        _ => "other",
    }
}

fn measure_io(st: &str, io: &StageIo, p: &mut Profile) {
    match io {
        StageIo::None => p.add(format!("io/{st}/none"), 1),
        StageIo::Vs { inputs, outputs } => {
            p.add(format!("io/{st}/inputs/{}", inputs.len()), 1);
            p.add(format!("io/{st}/outputs/{}", outputs.len()), 1);
            for o in outputs {
                if o.fp16 {
                    p.add(format!("io/{st}/out_fp16"), 1);
                }
            }
        }
        StageIo::Ps {
            inputs,
            db_shader_control,
            patches,
            input_addr,
        } => {
            p.add(format!("io/ps/inputs/{}", inputs.len()), 1);
            p.add(format!("io/ps/mrts/{}", patches.len()), 1);
            p.add(format!("io/ps/input_addr/{input_addr:x}"), 1);
            p.add(format!("io/ps/db_shader_control/{db_shader_control:x}"), 1);
            for i in inputs {
                p.add(
                    format!(
                        "io/ps/input/{}{}{}",
                        if i.flat { "flat" } else { "interp" },
                        if i.fp16 { "_fp16" } else { "" },
                        if i.pack2 { "_pack2" } else { "" }
                    ),
                    1,
                );
            }
        }
        StageIo::Cs(c) => {
            p.add(
                format!(
                    "io/cs/threads/{}x{}x{}",
                    c.threads[0], c.threads[1], c.threads[2]
                ),
                1,
            );
            p.add(format!("io/cs/user_sgprs/{}", (c.rsrc2 >> 1) & 0x1f), 1);
            p.add(
                format!(
                    "io/cs/lds/{}",
                    bucket(u64::from((c.rsrc2 >> 15) & 0x1ff) * 512)
                ),
                1,
            );
        }
        StageIo::Ms(m) => {
            p.add(format!("io/ms/threads/{}", m.threads), 1);
            p.add(
                format!("io/ms/max_vertices/{}", bucket(m.max_vertices.into())),
                1,
            );
            p.add(
                format!("io/ms/max_primitives/{}", bucket(m.max_primitives.into())),
                1,
            );
            p.add(format!("io/ms/topology/{}", m.topology), 1);
            p.add(format!("io/ms/outputs/{}", m.outputs.len()), 1);
            p.add(format!("io/ms/lds/{}", bucket(m.lds_bytes.into())), 1);
        }
    }
}

fn measure_cfg(st: &str, prog: &ir::Program, p: &mut Profile) {
    let n = prog.blocks.len();
    p.add(format!("cfg/{st}/blocks/{}", bucket(n as u64)), 1);
    let mut branches = 0u64;
    for b in &prog.blocks {
        match b.exit {
            Exit::Branch { .. } => {
                branches += 1;
                if let Some(last) = b.insts.last() {
                    p.add(format!("cfg/branch/{}", last.name()), 1);
                }
            }
            Exit::Indirect => p.add("cfg/indirect", 1),
            _ => {}
        }
        if b.preds.len() > 2 {
            p.add(
                format!("cfg/join_preds/{}", bucket(b.preds.len() as u64)),
                1,
            );
        }
    }
    p.add(format!("cfg/{st}/branches/{}", bucket(branches)), 1);

    // Back edges by DFS: loop headers and their nesting.
    let mut state = vec![0u8; n];
    let mut headers: HashSet<usize> = HashSet::new();
    let mut latches = 0u64;
    let mut stack = vec![(0usize, 0usize)];
    if n > 0 {
        state[0] = 1;
    }
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        let succ = prog.blocks[b].exit.successors();
        if *i < succ.len() {
            let s = succ[*i];
            *i += 1;
            match state[s] {
                0 => {
                    state[s] = 1;
                    stack.push((s, 0));
                }
                1 => {
                    headers.insert(s);
                    latches += 1;
                }
                _ => {}
            }
        } else {
            state[b] = 2;
            stack.pop();
        }
    }
    p.add(
        format!("cfg/{st}/loops/{}", bucket(headers.len() as u64)),
        1,
    );
    p.add(format!("cfg/{st}/latches/{}", bucket(latches)), 1);
    // Nesting: a header inside another header's loop body, approximated by
    // offset ranges (latch offsets are past the header's).
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for b in 0..n {
        for s in prog.blocks[b].exit.successors() {
            if headers.contains(&s) && prog.blocks[s].offset <= prog.blocks[b].offset {
                ranges.push((prog.blocks[s].offset, prog.blocks[b].offset));
            }
        }
    }
    let depth = ranges
        .iter()
        .map(|&(h, _)| ranges.iter().filter(|&&(a, z)| a <= h && h <= z).count())
        .max()
        .unwrap_or(0);
    p.add(format!("cfg/{st}/loop_depth/{depth}"), 1);
}
