//! Differential harness: two translator builds on the same console
//! programs, compared on interface, validity and execution.
//!
//! - [`iface`]: a translation's host interface as text (written per
//!   revision by `fuzz-diff translate`, read back by the harness).
//! - [`values`], [`world`]: seeded, edge-biased console state and its host
//!   binding for one translation.
//! - `exec` (Windows build, `--features exec`; under Wine on Linux): runs
//!   translations on a D3D12 device and compares their outputs.
//! - [`oracle`]: files through which a third executor (console semantics)
//!   takes a world and gives its outputs.
//! - [`demo`]: hand-written programs and a compute container writer.

pub mod demo;
#[cfg(all(windows, feature = "exec"))]
pub mod exec;
pub mod iface;
pub mod oracle;
pub mod side;
pub mod values;
pub mod world;

use larp_shader::native::{HwStage, NativeProgram};
use larp_shader::{Container, FourCC};

/// The program `emit::translate` translates from `container`.
pub fn program(container: &[u8]) -> Result<NativeProgram, String> {
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let part = c.part(FourCC::DXIL).ok_or("no DXIL part")?;
    larp_shader::native_programs(part.data)
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or_else(|| "no vertex, pixel, compute or mesh program".into())
}

/// A `ShaderError`'s kind, for the report.
pub fn error_kind(e: &larp_shader::ShaderError) -> &'static str {
    match e {
        larp_shader::ShaderError::NotDxbc => "not-dxbc",
        larp_shader::ShaderError::Malformed(_) => "malformed",
        larp_shader::ShaderError::Isa { .. } => "isa",
        larp_shader::ShaderError::Unsupported { .. } => "unsupported",
    }
}

/// The first difference of two output sets: (buffer, byte, old word, new word).
pub fn first_difference(
    old: &[(world::BufKey, Vec<u8>)],
    new: &[(world::BufKey, Vec<u8>)],
) -> Option<(String, usize, u32, u32)> {
    for (k, a) in old {
        let Some((_, b)) = new.iter().find(|(kk, _)| kk == k) else {
            return Some((format!("{k} (only old)"), 0, 0, 0));
        };
        if a != b {
            let at = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
            let word = |v: &[u8]| {
                let w = at & !3;
                v.get(w..w + 4).map_or(0, |s| u32::from_le_bytes(s.try_into().unwrap()))
            };
            return Some((k.to_string(), at & !3, word(a), word(b)));
        }
    }
    new.iter().find(|(k, _)| !old.iter().any(|(kk, _)| kk == k)).map(|(k, _)| (format!("{k} (only new)"), 0, 0, 0))
}

/// Differing dwords of two output sets, counted.
pub fn differing_words(old: &[(world::BufKey, Vec<u8>)], new: &[(world::BufKey, Vec<u8>)]) -> usize {
    old.iter()
        .filter_map(|(k, a)| new.iter().find(|(kk, _)| kk == k).map(|(_, b)| (a, b)))
        .map(|(a, b)| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count())
        .sum()
}
