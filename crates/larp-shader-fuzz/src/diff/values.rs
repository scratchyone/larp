//! Seeded, edge-biased input words: the values where translations of
//! float, integer and packed-half code part ways (signed zeros, infinities,
//! NaNs of several payloads, denormals, the 2^24 boundary of exact float
//! integers, integer extremes, packed f16 specials), mixed with plain random
//! words and small numbers.

/// SplitMix64: small, seedable, good enough to spread inputs.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    /// A generator for one named stream of `seed` (a buffer, a constant).
    pub fn stream(seed: u64, name: &str) -> Self {
        Rng::new(seed ^ fnv(name.as_bytes()).rotate_left(17))
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.next() % n }
    }

    pub fn word(&mut self) -> u32 {
        self.next() as u32
    }
}

pub fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// f32 bit patterns at the edges.
pub const F32_EDGES: &[u32] = &[
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // canonical qNaN
    0xffc0_0000, // -qNaN
    0x7f80_0001, // sNaN, payload 1
    0x7fbf_ffff, // sNaN, full payload
    0x7fc0_1234, // qNaN with payload
    0x0000_0001, // smallest denormal
    0x007f_ffff, // largest denormal
    0x8000_0001, // -smallest denormal
    0x807f_ffff, // -largest denormal
    0x0080_0000, // smallest normal
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x3f00_0000, // 0.5
    0x3eff_ffff, // just below 0.5
    0x3f7f_ffff, // just below 1
    0x4b80_0000, // 2^24
    0x4b7f_ffff, // 2^24 - 1
    0x4b80_0001, // 2^24 + 2
    0xcb80_0000, // -2^24
    0x4f00_0000, // 2^31
    0x4f80_0000, // 2^32
    0xcf00_0000, // -2^31
    0x7f7f_ffff, // largest finite
    0xff7f_ffff, // most negative finite
    0x3fc9_0fdb, // pi/2
    0x4049_0fdb, // pi
    0x4b40_0000, // 1.5 * 2^23 (round-to-int magic)
];

/// Integer bit patterns at the edges.
pub const INT_EDGES: &[u32] = &[
    0,
    1,
    2,
    3,
    31,
    32,
    33,
    63,
    64,
    0xff,
    0x100,
    0xffff,
    0x1_0000,
    0x00ff_ffff, // 2^24 - 1
    0x0100_0000, // 2^24
    0x0100_0001, // 2^24 + 1
    0x7fff_ffff,
    0x8000_0000,
    0x8000_0001,
    0xffff_fffe,
    0xffff_ffff,
    0xff80_0000, // -2^23 as i32
];

/// Packed pairs of f16 edges.
pub const F16_EDGES: &[u16] = &[
    0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0x0001, 0x03ff, 0x8001, 0x0400, 0x3c00, 0xbc00, 0x7bff,
    0x3800, 0x67ff, 0x6800,
];

/// One input word: about half are edge values.
pub fn edge_word(r: &mut Rng) -> u32 {
    match r.below(20) {
        0..=6 => F32_EDGES[r.below(F32_EDGES.len() as u64) as usize],
        7..=9 => INT_EDGES[r.below(INT_EDGES.len() as u64) as usize],
        10 => {
            let lo = F16_EDGES[r.below(F16_EDGES.len() as u64) as usize];
            let hi = F16_EDGES[r.below(F16_EDGES.len() as u64) as usize];
            u32::from(lo) | u32::from(hi) << 16
        }
        11..=12 => r.below(64) as u32,
        13..=15 => {
            // A float of moderate size, either sign.
            let v = (r.next() >> 40) as f32 / (1u64 << 22) as f32 - 2.0;
            v.to_bits()
        }
        _ => r.word(),
    }
}

/// `n` bytes of edge-biased words.
pub fn fill(r: &mut Rng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        v.extend_from_slice(&edge_word(r).to_le_bytes());
    }
    v.truncate(n);
    v
}
