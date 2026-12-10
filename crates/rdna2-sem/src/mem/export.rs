// SPDX-License-Identifier: GPL-3.0-or-later
//! EXP (guide chapter 11): an export is recorded exactly as issued.

use super::{MemState, WaveIn};
use crate::bv::Bv;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpFields {
    /// 6 bits: 0-7 MRT, 8 Z, 9 null, 12-16 POS0-4, 20 primitive, 32-63 PARAM0-31.
    pub target: u8,
    /// 4 bits. COMPR: bit 0 enables VSRC0 (R, G as f16 pairs), bit 2 VSRC1 (B, A).
    pub en: u8,
    pub compr: bool,
    pub done: bool,
    pub vm: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Mrt(u8),
    Z,
    Null,
    Pos(u8),
    Prim,
    Param(u8),
    Reserved(u8),
}

impl Target {
    pub fn of(t: u8) -> Target {
        match t {
            0..=7 => Target::Mrt(t),
            8 => Target::Z,
            9 => Target::Null,
            12..=16 => Target::Pos(t - 12),
            20 => Target::Prim,
            32..=63 => Target::Param(t - 32),
            _ => Target::Reserved(t),
        }
    }
}

/// One export instruction's record.
#[derive(Debug, Clone)]
pub struct Export<B: Bv> {
    pub fields: ExpFields,
    pub target: Target,
    /// EXEC when issued (`lanes` bits): the lanes that export, and the valid mask
    /// when `vm`.
    pub exec: B,
    /// Per channel, per lane: the 32-bit data, `None` when the channel is not
    /// enabled. Without COMPR channel i is VSRCi; with COMPR, channel 0 holds R
    /// (bits 15:0) and G, channel 1 holds B and A, channels 2 and 3 are `None`.
    pub data: [Option<Vec<B>>; 4],
}

/// Records an export. `vsrc[i]` are the per-lane values of the VGPR in field
/// VSRCi (`None` where the caller has no register for it); only enabled channels
/// are read.
pub fn export<B: Bv>(
    st: &mut MemState<B>,
    w: &WaveIn<B>,
    f: &ExpFields,
    vsrc: [Option<Vec<B>>; 4],
) {
    let en = |bit: u8| f.en >> bit & 1 != 0;
    let mut data: [Option<Vec<B>>; 4] = [None, None, None, None];
    if f.compr {
        if en(0) || en(1) {
            data[0] = vsrc[0].clone();
        }
        if en(2) || en(3) {
            data[1] = vsrc[1].clone();
        }
    } else {
        for (i, d) in data.iter_mut().enumerate() {
            if en(i as u8) {
                *d = vsrc[i].clone();
            }
        }
    }
    for d in data.iter().flatten() {
        assert_eq!(d.len(), w.lanes as usize);
    }
    st.exports.push(Export {
        fields: *f,
        target: Target::of(f.target),
        exec: w.exec.clone(),
        data,
    });
}
