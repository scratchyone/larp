//! A translation's host interface as text: every [`HostShader`] field but the
//! DXIL bytes, in two forms.
//!
//! - `bind.*` lines: the fields a host needs to bind the shader, one per line,
//!   which [`parse`] reads back (by the harness build, which may be another
//!   larp revision than the one that wrote them).
//! - after a `--- debug ---` line, the shader's `{:#?}` with the DXIL left
//!   out: every field, whatever the revision has, for comparing two
//!   translations' interfaces word for word.

use larp_shader::RootType;
use larp_shader::emit::{HostShader, StaticSampler, UserData};
use larp_shader::native::HwStage;
use larp_shader::resource::RootIndexedView;

pub const DEBUG_MARK: &str = "--- debug ---";

fn root_text(r: RootType) -> String {
    match r {
        RootType::Constants => "constants".into(),
        RootType::Descriptor => "descriptor".into(),
        RootType::Table => "table".into(),
        RootType::ImmediateSampler => "immediate-sampler".into(),
        RootType::ResourceHeap => "resource-heap".into(),
        RootType::SamplerHeap => "sampler-heap".into(),
        RootType::Other(n) => format!("other:{n}"),
    }
}

fn root_parse(s: &str) -> Option<RootType> {
    Some(match s {
        "constants" => RootType::Constants,
        "descriptor" => RootType::Descriptor,
        "table" => RootType::Table,
        "immediate-sampler" => RootType::ImmediateSampler,
        "resource-heap" => RootType::ResourceHeap,
        "sampler-heap" => RootType::SamplerHeap,
        o => RootType::Other(o.strip_prefix("other:")?.parse().ok()?),
    })
}

fn stage_text(s: HwStage) -> &'static str {
    match s {
        HwStage::Ls => "ls",
        HwStage::Hs => "hs",
        HwStage::Es => "es",
        HwStage::Gs => "gs",
        HwStage::Vs => "vs",
        HwStage::Ps => "ps",
        HwStage::Ms => "ms",
        HwStage::Cs => "cs",
    }
}

fn stage_parse(s: &str) -> Option<HwStage> {
    Some(match s {
        "ls" => HwStage::Ls,
        "hs" => HwStage::Hs,
        "es" => HwStage::Es,
        "gs" => HwStage::Gs,
        "vs" => HwStage::Vs,
        "ps" => HwStage::Ps,
        "ms" => HwStage::Ms,
        "cs" => HwStage::Cs,
        _ => return None,
    })
}

fn list<T>(v: &[T], f: impl Fn(&T) -> String) -> String {
    v.iter().map(f).collect::<Vec<_>>().join(" ")
}

/// The text of `s`'s interface (both forms).
pub fn dump(s: &HostShader) -> String {
    let mut o = String::new();
    let mut line = |k: &str, v: String| {
        o.push_str("bind.");
        o.push_str(k);
        o.push(' ');
        o.push_str(&v);
        o.push('\n');
    };
    line("stage", stage_text(s.stage).into());
    line("user_data", list(&s.user_data, |u| format!("{}:{}:{}:{}", u.index, u.slot, root_text(u.root), u.dword)));
    line("samplers", list(&s.samplers, |w| format!("{:x}:{:x}:{:x}:{:x}", w[0], w[1], w[2], w[3])));
    line(
        "static_samplers",
        list(&s.static_samplers, |d| {
            format!(
                "{}:{}:{}:{}:{:x}:{}:{}:{}:{:x}:{:x}",
                d.filter,
                d.address[0],
                d.address[1],
                d.address[2],
                d.mip_lod_bias.to_bits(),
                d.max_anisotropy,
                d.comparison,
                d.border,
                d.min_lod.to_bits(),
                d.max_lod.to_bits()
            )
        }),
    );
    line("root_cbvs", list(&s.root_cbvs, |x| x.to_string()));
    line("root_srvs", list(&s.root_srvs, |x| x.to_string()));
    line("root_uavs", list(&s.root_uavs, |x| x.to_string()));
    line(
        "root_indexed_views",
        list(&s.root_indexed_views, |r| {
            format!("{}:{}:{}:{}:{}", r.table_slot, r.constant_slot, r.constant_dword, r.byte_offset, r.shift)
        }),
    );
    line("half_views", list(&s.half_views, |(a, b)| format!("{a}:{b}")));
    line("half_accesses", s.half_accesses.to_string());
    line("lds_meetings", format!("{} {}", s.lds_meetings[0], s.lds_meetings[1]));
    line("constant_reads", list(&s.constant_reads, |(a, b, c, d)| format!("{a}:{b}:{c}:{d}")));
    line("slot_views", list(&s.slot_views, |(a, b)| format!("{a}:{b}")));
    line("table_cbvs", list(&s.table_cbvs, |(a, b)| format!("{a}:{b}")));
    o.push_str(DEBUG_MARK);
    o.push('\n');
    let mut shown = s.clone();
    shown.dxil = Vec::new();
    o.push_str(&format!("{shown:#?}\n"));
    o
}

/// The debug form alone (what two interfaces are compared on).
pub fn debug_part(text: &str) -> &str {
    text.find(DEBUG_MARK).map_or(text, |at| &text[at..])
}

fn nums<const N: usize>(s: &str, hex: bool) -> Result<[u32; N], String> {
    let v: Vec<u32> = s
        .split(':')
        .map(|x| if hex { u32::from_str_radix(x, 16) } else { x.parse() })
        .collect::<Result<_, _>>()
        .map_err(|e| format!("{s}: {e}"))?;
    v.try_into().map_err(|_| format!("{s}: want {N} fields"))
}

/// The interface [`dump`] wrote, with `dxil`.
pub fn parse(text: &str, dxil: Vec<u8>) -> Result<HostShader, String> {
    let mut s = HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        table_cbvs: Vec::new(),
    };
    let bytes = |v: &str| -> Result<Vec<u8>, String> {
        v.split_whitespace().map(|x| x.parse::<u8>().map_err(|e| e.to_string())).collect()
    };
    let pairs = |v: &str| -> Result<Vec<(u8, u32)>, String> {
        v.split_whitespace()
            .map(|x| nums::<2>(x, false).map(|[a, b]| (a as u8, b)))
            .collect()
    };
    for l in text.lines() {
        if l == DEBUG_MARK {
            break;
        }
        let Some(l) = l.strip_prefix("bind.") else { continue };
        let (k, v) = l.split_once(' ').unwrap_or((l, ""));
        match k {
            "stage" => s.stage = stage_parse(v).ok_or_else(|| format!("stage {v}"))?,
            "user_data" => {
                for x in v.split_whitespace() {
                    let f: Vec<&str> = x.split(':').collect();
                    let (index, slot, root, dword) = match f.as_slice() {
                        [a, b, c, d] => (a, b, c.to_string(), d),
                        [a, b, c, n, d] => (a, b, format!("{c}:{n}"), d),
                        _ => return Err(format!("user_data {x}")),
                    };
                    s.user_data.push(UserData {
                        index: index.parse().map_err(|_| x.to_string())?,
                        slot: slot.parse().map_err(|_| x.to_string())?,
                        root: root_parse(&root).ok_or_else(|| x.to_string())?,
                        dword: dword.parse().map_err(|_| x.to_string())?,
                    });
                }
            }
            "samplers" => {
                for x in v.split_whitespace() {
                    s.samplers.push(nums::<4>(x, true)?);
                }
            }
            "static_samplers" => {
                for x in v.split_whitespace() {
                    let f: Vec<&str> = x.split(':').collect();
                    if f.len() != 10 {
                        return Err(format!("static sampler {x}"));
                    }
                    let d = |i: usize| f[i].parse::<u32>().map_err(|_| x.to_string());
                    let h = |i: usize| u32::from_str_radix(f[i], 16).map_err(|_| x.to_string());
                    s.static_samplers.push(StaticSampler {
                        filter: d(0)?,
                        address: [d(1)?, d(2)?, d(3)?],
                        mip_lod_bias: f32::from_bits(h(4)?),
                        max_anisotropy: d(5)?,
                        comparison: d(6)?,
                        border: d(7)?,
                        min_lod: f32::from_bits(h(8)?),
                        max_lod: f32::from_bits(h(9)?),
                    });
                }
            }
            "root_cbvs" => s.root_cbvs = bytes(v)?,
            "root_srvs" => s.root_srvs = bytes(v)?,
            "root_uavs" => s.root_uavs = bytes(v)?,
            "root_indexed_views" => {
                for x in v.split_whitespace() {
                    let [a, b, c, d, e] = nums::<5>(x, false)?;
                    s.root_indexed_views.push(RootIndexedView {
                        table_slot: a as u8,
                        constant_slot: b as u8,
                        constant_dword: c,
                        byte_offset: d,
                        shift: e as u8,
                    });
                }
            }
            "half_views" => s.half_views = pairs(v)?,
            "half_accesses" => s.half_accesses = v.trim().parse().map_err(|_| v.to_string())?,
            "lds_meetings" => {
                let f: Vec<u32> = v.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                s.lds_meetings = [f.first().copied().unwrap_or(0), f.get(1).copied().unwrap_or(0)];
            }
            "constant_reads" => {
                for x in v.split_whitespace() {
                    let [a, b, c, d] = nums::<4>(x, false)?;
                    s.constant_reads.push((a as u8, b, c, d));
                }
            }
            "slot_views" => s.slot_views = pairs(v)?,
            "table_cbvs" => s.table_cbvs = pairs(v)?,
            _ => {}
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let s = HostShader {
            stage: HwStage::Cs,
            dxil: vec![1, 2, 3],
            user_data: vec![
                UserData { index: 0, slot: 1, root: RootType::Table, dword: 0 },
                UserData { index: 3, slot: 2, root: RootType::Other(0x103), dword: 7 },
            ],
            samplers: vec![[1, 0xffff_ffff, 3, 4]],
            static_samplers: vec![StaticSampler {
                filter: 21,
                address: [1, 2, 3],
                mip_lod_bias: -0.5,
                max_anisotropy: 4,
                comparison: 2,
                border: 1,
                min_lod: 0.0,
                max_lod: 1000.0,
            }],
            root_cbvs: vec![3],
            root_srvs: vec![252, 255],
            root_uavs: vec![253],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 16,
                shift: 5,
            }],
            half_views: vec![(1, 8)],
            half_accesses: 2,
            lds_meetings: [3, 1],
            constant_reads: vec![(1, 2, 64, 0)],
            slot_views: vec![(1, u32::MAX)],
            table_cbvs: vec![(1, 0)],
        };
        let t = dump(&s);
        assert_eq!(parse(&t, vec![1, 2, 3]).unwrap(), s);
    }
}
