//! Operand values: edge values per type, and a small fast PRNG for the rest.

use rdna2_sem::ops::Ty;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

const F32_EDGES: &[u32] = &[
    0x0000_0000, 0x0000_0001, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x3F80_0000, 0x3FC0_0000, 0x4000_0000,
    0x3F00_0000, 0x3F7F_FFFF, 0x3F80_0001, 0x7F7F_FFFF, 0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x7FC1_2345,
    0x4B80_0000, 0x4B00_0000, 0x4F00_0000, 0x4F80_0000, 0x3E80_0000, 0x4049_0FDB, 0x3400_0000, 0x0040_0000,
    0x7EFF_FFFF, 0x3A80_0000, 0x4780_0000, 0x477F_E000, 0x387F_C000, 0x3880_0000, 0x33800000, 0x5F80_0000,
];
const F16_EDGES: &[u16] = &[
    0x0000, 0x0001, 0x03FF, 0x0400, 0x0401, 0x3C00, 0x3E00, 0x4000, 0x3800, 0x3BFF, 0x3C01, 0x7BFF, 0x7C00,
    0x7E00, 0x7C01, 0x7E55, 0x6400, 0x5800, 0x1400, 0x0200, 0x7800, 0x4248,
];
const F64_EDGES: &[u64] = &[
    0, 1, 0x000F_FFFF_FFFF_FFFF, 0x0010_0000_0000_0000, 0x3FF0_0000_0000_0000, 0x3FF8_0000_0000_0000,
    0x4000_0000_0000_0000, 0x3FE0_0000_0000_0000, 0x7FEF_FFFF_FFFF_FFFF, 0x7FF0_0000_0000_0000,
    0x7FF8_0000_0000_0000, 0x7FF0_0000_0000_0001, 0x4340_0000_0000_0000, 0x41E0_0000_0000_0000,
    0x3810_0000_0000_0000, 0x36A0_0000_0000_0000, 0x47EF_FFFF_E000_0000, 0x3FF0_0000_0000_0001,
];
const B32_EDGES: &[u32] = &[
    0, 1, 2, 3, 15, 16, 17, 23, 24, 31, 32, 33, 63, 64, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x1_0000,
    0x00FF_FFFF, 0x0100_0000, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xFFFF_FFFF, 0xFFFF_FFFE, 0xAAAA_AAAA,
    0x5555_5555, 0x1234_5678, 0xFF80_0000, 0x0080_0000,
];

/// Edge values of `t`, both signs for floats.
pub fn edges(t: Ty) -> Vec<u64> {
    let signed = |v: Vec<u64>, sign: u64| v.iter().flat_map(|&x| [x, x | sign]).collect::<Vec<_>>();
    match t {
        Ty::F32 => signed(F32_EDGES.iter().map(|&x| u64::from(x)).collect(), 0x8000_0000),
        Ty::F16 => signed(F16_EDGES.iter().map(|&x| u64::from(x)).collect(), 0x8000),
        Ty::F64 => signed(F64_EDGES.to_vec(), 1 << 63),
        Ty::B32 => B32_EDGES.iter().map(|&x| u64::from(x)).collect(),
        Ty::B16 => B32_EDGES.iter().map(|&x| u64::from(x & 0xFFFF)).chain([0xFFFF, 0x8000, 0x7FFF]).collect(),
        Ty::B64 => B32_EDGES
            .iter()
            .flat_map(|&x| [u64::from(x), u64::from(x) << 32, u64::from(x) | 0xFFFF_FFFF_0000_0000])
            .collect(),
        Ty::Pk16 => {
            let h = edges(Ty::F16);
            let mut v = Vec::new();
            for (k, &a) in h.iter().enumerate() {
                v.push(a | h[(k * 7 + 3) % h.len()] << 16);
                v.push(a | a << 16);
            }
            v
        }
        Ty::Bit => vec![0, 1],
    }
}

/// A random value of `t`: raw bits, or a float with a small exponent spread
/// (so that sums and products land near each other), or an edge.
pub fn random(t: Ty, r: &mut Rng) -> u64 {
    let x = r.next();
    let w = t.width();
    let m = if w >= 64 { !0 } else { (1u64 << w) - 1 };
    match (t, x % 8) {
        (Ty::Bit, _) => x >> 7 & 1,
        (_, 0) => {
            let e = edges(t);
            e[(x >> 8) as usize % e.len()]
        }
        (Ty::F32, 1..=4) => (x >> 8 & 0x807F_FFFF) | ((0x70 + (x >> 40) % 0x20) << 23),
        (Ty::F16, 1..=4) => (x >> 8 & 0x83FF) | ((8 + (x >> 40) % 16) << 10),
        (Ty::F64, 1..=4) => (x & 0x800F_FFFF_FFFF_FFFF) | ((0x3F0 + (x >> 20) % 0x20) << 52),
        (Ty::Pk16, 1..=4) => {
            let a = random(Ty::F16, r);
            let b = random(Ty::F16, r);
            a | b << 16
        }
        _ => r.next() & m,
    }
}
