//! O(1) lookup of legacy `95bc573` / `bb09b20` translated shader cache entries
//! (`C:\larp\cache\shaders\`) without embedding ~1.8 MB of historical translator
//! source files or scanning the shader cache directory.
//!
//! Because BLAKE3 hashes streams as a binary Merkle tree of 1024-byte chunks,
//! the entire fixed prefix of `95bc573`'s `shader_cache::build()` (all 37
//! `larp_shader::sources()` files + `shader_cache.rs` + `"0.1.0"`) collapses to
//! 5 chaining values (160 bytes) plus 361 tail bytes. Appending the runtime host
//! parameters (`loop_limit`, `view_heap_limit`, `view_title_limit`, `wave32`,
//! `SWITCHES`, `shader_opt = 127`) reproduces the exact 32-byte `build` key of
//! `bin-95bc573` / `bin-d356c7d` / `bin-bb09b20` in < 1 us.

const IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];
const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;

#[inline]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

fn round(s: &mut [u32; 16], m: &[u32; 16]) {
    g(s, 0, 4, 8, 12, m[0], m[1]);
    g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);
    g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]);
    g(s, 3, 4, 9, 14, m[14], m[15]);
}

fn compress(
    cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 8] {
    let mut s = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = block_words;
    for r in 0..7 {
        round(&mut s, &m);
        if r < 6 {
            let mut next = [0u32; 16];
            for i in 0..16 {
                next[i] = m[MSG_PERM[i]];
            }
            m = next;
        }
    }
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = s[i] ^ s[i + 8];
    }
    out
}

fn read_block_words(slice: &[u8]) -> [u32; 16] {
    let mut buf = [0u8; 64];
    buf[..slice.len()].copy_from_slice(slice);
    let mut words = [0u32; 16];
    for (w, chunk) in words.iter_mut().zip(buf.chunks_exact(4)) {
        *w = u32::from_le_bytes(chunk.try_into().unwrap());
    }
    words
}

fn chunk_cv(chunk: &[u8], counter: u64) -> [u32; 8] {
    debug_assert_eq!(chunk.len(), 1024);
    let mut cv = IV;
    for off in (0..1024).step_by(64) {
        let flags = if off == 0 { CHUNK_START } else { 0 } | if off == 960 { CHUNK_END } else { 0 };
        cv = compress(
            cv,
            read_block_words(&chunk[off..off + 64]),
            counter,
            64,
            flags,
        );
    }
    cv
}

fn parent_cv(left: [u32; 8], right: [u32; 8]) -> [u32; 8] {
    let mut words = [0u32; 16];
    words[..8].copy_from_slice(&left);
    words[8..].copy_from_slice(&right);
    compress(IV, words, 0, 64, PARENT)
}

/// Resumable BLAKE3 Merkle prefix state for computing `blake3(prefix || suffix)`
/// without keeping the entire prefix in memory.
pub(crate) struct Blake3PrefixState<'a> {
    pub(crate) cv_stack: &'a [[u32; 8]],
    pub(crate) chunk_counter: u64,
    pub(crate) tail: &'a [u8],
}

impl Blake3PrefixState<'_> {
    #[cfg(test)]
    pub(crate) fn from_prefix(prefix: &[u8]) -> (Vec<[u32; 8]>, u64, Vec<u8>) {
        let mut stack: Vec<[u32; 8]> = Vec::new();
        // In BLAKE3 a chunk is only finalized as a non-root CV once at least
        // one byte follows it; keep the final 1..=1024 bytes in `tail`.
        let n_chunks = if prefix.is_empty() {
            0
        } else {
            (prefix.len() - 1) / 1024
        };
        for c in 0..n_chunks {
            let mut new_cv = chunk_cv(&prefix[c * 1024..(c + 1) * 1024], c as u64);
            let mut total = (c + 1) as u64;
            while (total & 1) == 0 {
                let left = stack.pop().expect("cv_stack underflow");
                new_cv = parent_cv(left, new_cv);
                total >>= 1;
            }
            stack.push(new_cv);
        }
        (stack, n_chunks as u64, prefix[n_chunks * 1024..].to_vec())
    }

    pub(crate) fn finalize_with_suffix(&self, suffix: &[u8]) -> [u8; 32] {
        let mut stack: Vec<[u32; 8]> = self.cv_stack.to_vec();
        let mut buf = Vec::with_capacity(self.tail.len() + suffix.len());
        buf.extend_from_slice(self.tail);
        buf.extend_from_slice(suffix);

        let mut c = self.chunk_counter;
        let mut pos = 0usize;
        while buf.len() - pos > 1024 {
            let mut new_cv = chunk_cv(&buf[pos..pos + 1024], c);
            c += 1;
            let mut total = c;
            while (total & 1) == 0 {
                let left = stack.pop().expect("cv_stack underflow");
                new_cv = parent_cv(left, new_cv);
                total >>= 1;
            }
            stack.push(new_cv);
            pos += 1024;
        }

        let rem = &buf[pos..];
        let mut cv = IV;
        let (last_cv, last_blk, last_len, last_flags) = if rem.is_empty() {
            (cv, [0u32; 16], 0u32, CHUNK_START | CHUNK_END)
        } else {
            let mut last = None;
            let mut off = 0usize;
            while off < rem.len() {
                let end = (off + 64).min(rem.len());
                let part = &rem[off..end];
                let blk = read_block_words(part);
                let flags = if off == 0 { CHUNK_START } else { 0 }
                    | if end == rem.len() { CHUNK_END } else { 0 };
                if end == rem.len() {
                    last = Some((cv, blk, part.len() as u32, flags));
                } else {
                    cv = compress(cv, blk, c, 64, flags);
                }
                off = end;
            }
            last.unwrap()
        };

        let out_words = if stack.is_empty() {
            compress(last_cv, last_blk, c, last_len, last_flags | ROOT)
        } else {
            let mut node_cv = compress(last_cv, last_blk, c, last_len, last_flags);
            while stack.len() > 1 {
                let left = stack.pop().expect("cv_stack underflow");
                node_cv = parent_cv(left, node_cv);
            }
            let left = stack.pop().expect("cv_stack underflow");
            let mut words = [0u32; 16];
            words[..8].copy_from_slice(&left);
            words[8..].copy_from_slice(&node_cv);
            compress(IV, words, 0, 64, PARENT | ROOT)
        };

        let mut out = [0u8; 32];
        for (i, word) in out_words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

/// Exact BLAKE3 prefix state of `95bc573` / `d356c7d` / `bb09b20` after hashing
/// all 37 `larp_shader::sources()` files + `shader_cache.rs` + `"0.1.0"`.
const LEGACY_95BC573_CHUNK_COUNTER: u64 = 1732;
const LEGACY_95BC573_CV_STACK: &[[u32; 8]] = &[
    [
        0x87e9_fe2e,
        0xf5bf_87c4,
        0x2099_ed7d,
        0x56e3_2799,
        0x1c44_05d6,
        0x5514_6269,
        0x6c4a_4733,
        0xaa27_e774,
    ],
    [
        0xb48c_3b53,
        0x24b6_1632,
        0xc656_5443,
        0x4763_e556,
        0x0eac_aa38,
        0x1ab9_9f2b,
        0x76b2_3cb3,
        0x6c31_c9ba,
    ],
    [
        0x1de8_fae6,
        0x5cc0_62cb,
        0x2229_e609,
        0x385e_50bc,
        0x12a3_3e47,
        0x2ff6_cbcb,
        0x6793_a388,
        0xc43f_f5af,
    ],
    [
        0xfeed_9192,
        0x97cc_0b29,
        0x368b_5702,
        0x669b_ee5a,
        0x872e_27dd,
        0x5ee5_ebbb,
        0x3af0_b5ff,
        0x6404_530c,
    ],
    [
        0xe9b6_6fcb,
        0xfc4f_0061,
        0x2e86_207b,
        0xf530_4bde,
        0x886a_41e5,
        0x8a28_f69e,
        0x3f89_32e0,
        0x07bf_4a4d,
    ],
];
const LEGACY_95BC573_TAIL: &[u8] = &[
    0x6f, 0x70, 0x65, 0x6e, 0x20, 0x70, 0x6f, 0x70, 0x75, 0x6c, 0x61, 0x74, 0x65, 0x64, 0x20, 0x73,
    0x68, 0x61, 0x64, 0x65, 0x72, 0x20, 0x63, 0x61, 0x63, 0x68, 0x65, 0x22, 0x29, 0x3b, 0x0a, 0x20,
    0x20, 0x20, 0x20, 0x70, 0x61, 0x67, 0x65, 0x5f, 0x62, 0x6f, 0x75, 0x6e, 0x64, 0x61, 0x72, 0x79,
    0x3a, 0x3a, 0x72, 0x65, 0x73, 0x69, 0x64, 0x65, 0x6e, 0x74, 0x5f, 0x62, 0x6f, 0x75, 0x6e, 0x64,
    0x61, 0x72, 0x79, 0x5f, 0x6c, 0x6f, 0x61, 0x64, 0x28, 0x26, 0x68, 0x6f, 0x73, 0x74, 0x2c, 0x20,
    0x7c, 0x63, 0x6f, 0x6e, 0x74, 0x61, 0x69, 0x6e, 0x65, 0x72, 0x7c, 0x20, 0x7b, 0x0a, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x6c, 0x6f, 0x6f, 0x6b, 0x75, 0x70, 0x28, 0x26, 0x63, 0x61,
    0x63, 0x68, 0x65, 0x2c, 0x20, 0x63, 0x6f, 0x6e, 0x74, 0x61, 0x69, 0x6e, 0x65, 0x72, 0x2c, 0x20,
    0x7c, 0x5f, 0x7c, 0x20, 0x70, 0x61, 0x6e, 0x69, 0x63, 0x21, 0x28, 0x22, 0x64, 0x69, 0x73, 0x6b,
    0x20, 0x63, 0x61, 0x63, 0x68, 0x65, 0x20, 0x64, 0x69, 0x64, 0x20, 0x6e, 0x6f, 0x74, 0x20, 0x73,
    0x65, 0x72, 0x76, 0x65, 0x20, 0x74, 0x68, 0x65, 0x20, 0x74, 0x72, 0x61, 0x6e, 0x73, 0x6c, 0x61,
    0x74, 0x69, 0x6f, 0x6e, 0x22, 0x29, 0x29, 0x0a, 0x20, 0x20, 0x20, 0x20, 0x7d, 0x29, 0x3b, 0x0a,
    0x20, 0x20, 0x20, 0x20, 0x61, 0x73, 0x73, 0x65, 0x72, 0x74, 0x5f, 0x65, 0x71, 0x21, 0x28, 0x63,
    0x6f, 0x75, 0x6e, 0x74, 0x73, 0x28, 0x29, 0x2c, 0x20, 0x28, 0x62, 0x65, 0x66, 0x6f, 0x72, 0x65,
    0x2e, 0x30, 0x20, 0x2b, 0x20, 0x31, 0x2c, 0x20, 0x62, 0x65, 0x66, 0x6f, 0x72, 0x65, 0x2e, 0x31,
    0x20, 0x2b, 0x20, 0x31, 0x29, 0x2c, 0x20, 0x22, 0x77, 0x61, 0x72, 0x6d, 0x20, 0x64, 0x69, 0x73,
    0x70, 0x61, 0x74, 0x63, 0x68, 0x20, 0x6d, 0x75, 0x73, 0x74, 0x20, 0x6c, 0x6f, 0x61, 0x64, 0x20,
    0x66, 0x72, 0x6f, 0x6d, 0x20, 0x64, 0x69, 0x73, 0x6b, 0x22, 0x29, 0x3b, 0x0a, 0x20, 0x20, 0x20,
    0x20, 0x73, 0x74, 0x64, 0x3a, 0x3a, 0x66, 0x73, 0x3a, 0x3a, 0x72, 0x65, 0x6d, 0x6f, 0x76, 0x65,
    0x5f, 0x64, 0x69, 0x72, 0x5f, 0x61, 0x6c, 0x6c, 0x28, 0x64, 0x69, 0x72, 0x29, 0x2e, 0x65, 0x78,
    0x70, 0x65, 0x63, 0x74, 0x28, 0x22, 0x72, 0x65, 0x6d, 0x6f, 0x76, 0x65, 0x20, 0x74, 0x65, 0x73,
    0x74, 0x20, 0x73, 0x68, 0x61, 0x64, 0x65, 0x72, 0x20, 0x63, 0x61, 0x63, 0x68, 0x65, 0x22, 0x29,
    0x3b, 0x0a, 0x7d, 0x0a, 0x30, 0x2e, 0x31, 0x2e, 0x30,
];

const LEGACY_95BC573_SWITCHES: &[&str] = &[
    "LARP_LOOP_REPORT",
    "LARP_MESH_EDGE_FLAGS",
    "LARP_SHADER_LOOP_LIMIT",
    "LARP_SHADER_OPT",
];
/// `bitcode::opt::ALL` in `95bc573` / `bb09b20` (`DEAD|FOLD|REUSE|FACTS|LOADS|FIXED|FIRST`).
const LEGACY_95BC573_OPT_ALL: u32 = 127;

pub(crate) fn legacy_95bc573_state() -> Blake3PrefixState<'static> {
    Blake3PrefixState {
        cv_stack: LEGACY_95BC573_CV_STACK,
        chunk_counter: LEGACY_95BC573_CHUNK_COUNTER,
        tail: LEGACY_95BC573_TAIL,
    }
}

/// Computes the `95bc573` / `bb09b20` `shader_cache::build()` digest for the
/// given runtime parameters.
pub(crate) fn compute_95bc573_build(
    loop_limit: u32,
    view_heap_limit: u32,
    view_title_limit: u32,
    wave32: bool,
    switch_values: impl Fn(&str) -> Option<Vec<u8>>,
    shader_opt: u32,
) -> [u8; 32] {
    let mut suffix = Vec::with_capacity(128);
    suffix.extend_from_slice(&loop_limit.to_le_bytes());
    suffix.extend_from_slice(&view_heap_limit.to_le_bytes());
    suffix.extend_from_slice(&view_title_limit.to_le_bytes());
    suffix.push(u8::from(wave32));
    for name in LEGACY_95BC573_SWITCHES {
        suffix.extend_from_slice(name.as_bytes());
        suffix.push(b'=');
        if let Some(val) = switch_values(name) {
            suffix.extend_from_slice(&val);
        }
        suffix.push(0);
    }
    suffix.extend_from_slice(&shader_opt.to_le_bytes());
    legacy_95bc573_state().finalize_with_suffix(&suffix)
}

/// Returns the candidate `95bc573` / `bb09b20` build keys for this host GPU and
/// environment. Always includes the default `LARP_SHADER_OPT`-unset key
/// (`shader_opt = 127`), plus the current env's `LARP_SHADER_OPT` variant if set.
pub(crate) fn legacy_95bc573_builds() -> Vec<[u8; 32]> {
    crate::descriptor::host::probe_view_limit();
    let limit = larp_shader::emit::loop_limit();
    let heap_limit = larp_shader::emit::view_heap_limit();
    let title_limit = larp_shader::emit::view_title_limit();
    let wave32 = larp_shader::emit::host_uses_wave32();

    let mut builds = Vec::with_capacity(2);
    // Default 95bc573 build (LARP_SHADER_OPT unset -> 127).
    let default_build = compute_95bc573_build(
        limit,
        heap_limit,
        title_limit,
        wave32,
        |name| {
            if name == "LARP_SHADER_OPT" {
                None
            } else {
                std::env::var_os(name).map(|v| v.as_encoded_bytes().to_vec())
            }
        },
        LEGACY_95BC573_OPT_ALL,
    );
    let hex_prefix: String = default_build[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    tracing::info!(
        loop_limit = limit,
        heap_limit,
        title_limit,
        wave32,
        build_prefix = %hex_prefix,
        "rolling shaders: initialized O(1) legacy 95bc573 shader-cache key"
    );
    builds.push(default_build);

    // If the user explicitly set LARP_SHADER_OPT, also check the matching legacy key.
    if let Ok(raw) = std::env::var("LARP_SHADER_OPT") {
        let parsed = raw
            .trim()
            .strip_prefix("0x")
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .or_else(|| raw.trim().parse::<u32>().ok())
            .map_or(LEGACY_95BC573_OPT_ALL, |n| n & LEGACY_95BC573_OPT_ALL);
        let env_build = compute_95bc573_build(
            limit,
            heap_limit,
            title_limit,
            wave32,
            |name| std::env::var_os(name).map(|v| v.as_encoded_bytes().to_vec()),
            parsed,
        );
        if env_build != default_build {
            builds.push(env_build);
        }
    }
    builds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_prefix_state_matches_reference_across_chunk_boundaries() {
        for &prefix_len in &[
            0usize, 1, 63, 64, 65, 512, 1023, 1024, 1025, 2048, 3500, 7777,
        ] {
            for &suffix_len in &[0usize, 1, 17, 64, 700, 1024, 1500] {
                let prefix: Vec<u8> = (0..prefix_len)
                    .map(|i| (i.wrapping_mul(31) ^ 0x5a) as u8)
                    .collect();
                let suffix: Vec<u8> = (0..suffix_len)
                    .map(|i| (i.wrapping_mul(17) ^ 0xa5) as u8)
                    .collect();
                let (stack, counter, tail) = Blake3PrefixState::from_prefix(&prefix);
                let state = Blake3PrefixState {
                    cv_stack: &stack,
                    chunk_counter: counter,
                    tail: &tail,
                };
                let got = state.finalize_with_suffix(&suffix);
                let mut ref_h = blake3::Hasher::new();
                ref_h.update(&prefix);
                ref_h.update(&suffix);
                let expected = *ref_h.finalize().as_bytes();
                assert_eq!(
                    got, expected,
                    "mismatch for prefix_len={prefix_len}, suffix_len={suffix_len}"
                );
            }
        }
    }

    #[test]
    fn legacy_95bc573_prefix_matches_extracted_digest() {
        let got =
            legacy_95bc573_state().finalize_with_suffix(b"test-suffix-verification-1234567890");
        let hex: String = got.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "05553f3ce3576e1ea8c075b020b558e3362ee806bf602901c33e4aa2cd144b9d"
        );
    }
}
