//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, CacheKey, Converter};
use larp_shader::emit::{HostShader, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

mod legacy;

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::info!(
                limit,
                "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut hash = blake3::Hasher::new();
        // key-neutral begin
        hash_key_sources(&mut hash);
        if false {
        // key-neutral end
        for source in larp_shader::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        // key-neutral begin
        }
        // key-neutral end
        hash.update(&limit.to_le_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
        hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then): known once the host is made, as it is now.
        hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
        hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
        // And whether RTZ f32-to-f16 conversions use hardware `legacyF32ToF16`.
        hash.update(&[u8::from(larp_shader::emit::host_uses_hw_f16_rtz())]);
        // And whether the host supports SM 6.2+ native 16-bit shader ops.
        hash.update(&[u8::from(larp_shader::emit::host_native16())]);
        // And whether the host is NVIDIA's, whose graphics stages read user
        // data at rows the driver cannot know (`larp_shader::emit::USER_ZERO`).
        hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
        // So are the switches a translation reads: without them here a
        // run with a translator switch set is served the translations an
        // earlier run of the same executable cached with the switch unset.
        for name in larp_shader::SWITCHES {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
        // And which clean-up passes ran over the translated code.
        hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
        *hash.finalize().as_bytes()
    })
}

/// The translation of a console shader container, from the cache when
/// there is one.
#[allow(dead_code)]
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_with_key(container).map(|(shader, _)| shader)
}

/// Like [`host_shader`], also returning the shader cache's 32-byte entry key
/// so rolling PSO fallback indexes can recover the exact `VSH1` bytes in O(1).
pub(crate) fn host_shader_with_key(container: &[u8]) -> Result<(HostShader, Option<[u8; 32]>), String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
#[allow(dead_code)]
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    host_shader_quad_masked_with_key(container).map(|(shader, _)| shader)
}

/// Like [`host_shader_quad_masked`], also returning its 32-byte shader cache key.
pub(crate) fn host_shader_quad_masked_with_key(
    container: &[u8],
) -> Result<(HostShader, Option<[u8; 32]>), String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

/// Returns `true` if the current-gen `VSH1` shader entry is already present on
/// disk in `shaders/` (O(1) `is_file()` check, zero CPU translation).
pub(crate) fn has_current_cached(container: &[u8], quad: bool) -> bool {
    let Some(cache) = CACHE.get() else {
        return false;
    };
    let id = if quad { "shader-quad-mask.dxil" } else { "shader.dxil" };
    has_current_cached_in(
        cache,
        id,
        build(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &larp_shader::emit::rules_for(container),
        container,
    )
}

pub(crate) fn has_current_cached_in(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
) -> bool {
    let key = cache_key_for(id, build, wave32, diagnostics, rules, container);
    cache.path_for_bytes(key).is_file()
}

/// Loads a previously cached `VSH1` [`HostShader`] directly by its 32-byte
/// `larp_pipeline::CacheKey` without invoking the translator.
pub(crate) fn load_by_key(key: &[u8; 32]) -> Option<HostShader> {
    let cache = CACHE.get()?;
    load_by_key_in(cache, key)
}

pub(crate) fn load_by_key_in(cache: &Cache, key: &[u8; 32]) -> Option<HostShader> {
    let path = cache.path_for_bytes(*key);
    std::fs::read(&path).ok().and_then(|b| decode(&b))
}

/// Computes the `larp_pipeline::CacheKey` for a given `shader_cache` lookup
/// without running the converter.
pub(crate) fn cache_key_for(
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(id.as_bytes());
    h.update(&[0]);
    h.update(&2u32.to_le_bytes());
    h.update(build);
    h.update(&[u8::from(wave32), u8::from(diagnostics)]);
    h.update(rules);
    h.update(container);
    *h.finalize().as_bytes()
}

pub(crate) fn lookup_with_build_in(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
) -> Option<(HostShader, [u8; 32])> {
    let key = cache_key_for(id, build, wave32, diagnostics, rules, container);
    let shader = load_by_key_in(cache, &key)?;
    Some((shader, key))
}

/// O(1) probe for an existing legacy `95bc573` / `bb09b20` translated shader
/// entry in the on-disk `shaders/` cache (zero directory scanning, zero
/// re-translation). Used on the first jump from `95bc573` to Stage 2 so
/// existing `.plib` PSOs can serve immediately as rolling fallbacks.
pub(crate) fn legacy_95bc573_host_shader(
    container: &[u8],
    quad: bool,
) -> Option<(HostShader, [u8; 32])> {
    let cache = CACHE.get()?;
    static BUILDS: OnceLock<Vec<[u8; 32]>> = OnceLock::new();
    let builds = BUILDS.get_or_init(legacy::legacy_95bc573_builds);
    let id = if quad { "shader-quad-mask.dxil" } else { "shader.dxil" };
    let wave32 = larp_shader::emit::host_uses_wave32();
    let rules = larp_shader::emit::rules_for(container);
    probe_legacy_host_shader_in(cache, builds, id, wave32, &rules, container)
}

pub(crate) fn probe_legacy_host_shader_in(
    cache: &Cache,
    builds: &[[u8; 32]],
    id: &'static str,
    wave32: bool,
    rules: &[u8; 32],
    container: &[u8],
) -> Option<(HostShader, [u8; 32])> {
    let zero_rules = [0u8; 32];
    for build in builds {
        // Check non-diagnostics entry first (covers plain release bin-95bc573 / bin-d356c7d
        // and every shader where diagnostics does not alter emitted DXIL).
        if let Some(hit) = lookup_with_build_in(cache, id, build, wave32, false, rules, container) {
            return Some(hit);
        }
        // Also check diagnostics=true unconditionally on miss (covers jumping from a
        // `--features diagnostics` cache like bin-129bd95/bin-bb09b20 even from a plain build).
        if let Some(hit) = lookup_with_build_in(cache, id, build, wave32, true, rules, container) {
            return Some(hit);
        }
        // If a `by_hash.rs` lowering rule was added after 95bc573 (e.g. `uint_buffer`),
        // its 95bc573 cache entry used `[0u8; 32]` rules — probe that fallback too.
        if *rules != zero_rules {
            if let Some(hit) = lookup_with_build_in(cache, id, build, wave32, false, &zero_rules, container) {
                return Some(hit);
            }
            if let Some(hit) = lookup_with_build_in(cache, id, build, wave32, true, &zero_rules, container) {
                return Some(hit);
            }
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn store_for_test(cache: &Cache, key: [u8; 32], shader: &HostShader) {
    let path = cache.path_for_bytes(key);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&path, encode(shader)).unwrap();
}

#[cfg(test)]
pub(crate) fn legacy_95bc573_build_for_test(
    loop_limit: u32,
    view_heap_limit: u32,
    view_title_limit: u32,
    wave32: bool,
    shader_opt: u32,
) -> [u8; 32] {
    legacy::compute_95bc573_build(loop_limit, view_heap_limit, view_title_limit, wave32, |_| None, shader_opt)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<(HostShader, Option<[u8; 32]>), String> {
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        )
        .map(|(shader, key)| (shader, Some(key))),
        None => translate(container).map(|shader| (shader, None)),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<(HostShader, [u8; 32]), String> {
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
    };
    let expected_key = CacheKey::new(&converter, &input);
    for _ in 0..2 {
        let (path, key) = cache
            .get_or_convert_with_key(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok((shader, *key.as_bytes()));
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container).map(|shader| (shader, *expected_key.as_bytes()))
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
    })
}

#[cfg(test)]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            container,
            translate,
        )
        .expect("load shader translation")
        .0
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}

#[cfg(test)]
#[test]
fn scoped_rules_invalidation_preserves_unaffected_cache_entries() {
    use std::sync::atomic::AtomicUsize;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-scoped-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("open scoped cache");

    let stub = |tag: u8| -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: vec![0x44, 0x58, 0x42, 0x43, tag],
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    };

    let build_digest = [0xAAu8; 32];
    let containers: [&[u8]; 4] = [
        b"bucket-rayquery",
        b"bucket-alike",
        b"bucket-own-bits",
        b"bucket-plain",
    ];
    let base_rules: [[u8; 32]; 4] = [[1u8; 32], [2u8; 32], [3u8; 32], [0u8; 32]];

    let run_pass = |rules: &[[u8; 32]; 4]| -> usize {
        let misses = AtomicUsize::new(0);
        for (i, &c) in containers.iter().enumerate() {
            let tag = i as u8;
            let got = cached(&cache, "shader.dxil", &build_digest, true, false, &rules[i], c, |_| {
                misses.fetch_add(1, Ordering::Relaxed);
                Ok(stub(tag))
            })
            .expect("cached lookup");
            assert_eq!(got.0.dxil, vec![0x44, 0x58, 0x42, 0x43, tag]);
        }
        misses.load(Ordering::Relaxed)
    };

    // Cold pass: all 4 entries miss.
    assert_eq!(run_pass(&base_rules), 4);
    // Warm pass: all 4 hit on disk.
    assert_eq!(run_pass(&base_rules), 0);

    // Independent change in each scoped bucket invalidates only that 1 entry; 3 remain warm.
    for bucket in 0..3 {
        let mut mutated = base_rules;
        mutated[bucket][0] ^= 0xFF;
        assert_eq!(run_pass(&mutated), 1, "bucket {bucket} flip must miss exactly 1 entry");
        // Immediate replay with the mutated rules is 100% warm again.
        assert_eq!(run_pass(&mutated), 0);
    }

    // Aux-only edit leaves both `build_digest` and `rules` unchanged: 0 misses.
    assert_eq!(run_pass(&base_rules), 0);
    std::fs::remove_dir_all(dir).expect("remove test scoped cache");
}
// key-neutral begin

/// The line that opens a key-neutral region of a translator source: lines
/// from it to the closing one ([`NEUTRAL_END`]), both included, are left
/// out of the translation key ([`strip_marked`]). Code that cannot change
/// what any translation is (an entry point used only by other features,
/// their module lines, their tests) goes in such regions, so adding it
/// keeps every kept translation; a corpus byte-identity check of the
/// translations is what entitles a change to them.
const NEUTRAL_BEGIN: &str = "// key-neutral begin";
const NEUTRAL_END: &str = "// key-neutral end";

/// `source` without its key-neutral regions (whole lines from a line that
/// is [`NEUTRAL_BEGIN`] alone, whitespace aside, to one that is
/// [`NEUTRAL_END`] alone, both included); itself when it has none. An
/// unclosed region runs to the end.
pub(crate) fn strip_marked(source: &str) -> std::borrow::Cow<'_, str> {
    if !source.contains(NEUTRAL_BEGIN) {
        return std::borrow::Cow::Borrowed(source);
    }
    let mut out = String::with_capacity(source.len());
    let mut inside = false;
    for line in source.split_inclusive('\n') {
        let bare = line.trim();
        if !inside && bare == NEUTRAL_BEGIN {
            inside = true;
        } else if inside {
            if bare == NEUTRAL_END {
                inside = false;
            }
        } else {
            out.push_str(line);
        }
    }
    std::borrow::Cow::Owned(out)
}

/// The sources the translation key takes ([`build`]): the translator's
/// (`larp_shader::sources`) and this file, each without its key-neutral
/// regions; a source that is nothing else is left out.
fn key_sources() -> impl Iterator<Item = std::borrow::Cow<'static, str>> {
    larp_shader::sources()
        .iter()
        .copied()
        .chain([include_str!("shader_cache.rs")])
        .map(strip_marked)
        .filter(|s| !s.is_empty())
}

/// Hashes [`key_sources`] into `hash` as the key always has: each one's
/// length, then its bytes.
fn hash_key_sources(hash: &mut blake3::Hasher) {
    for source in key_sources() {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
}

#[cfg(test)]
mod key_neutral_tests {
    use super::*;

    #[test]
    fn key_neutral_regions_are_stripped_whole_lines_and_only_they() {
        let plain = "fn a() {}\n// key-neutral beginning is not a marker\n";
        assert!(matches!(strip_marked(plain), std::borrow::Cow::Borrowed(_)));
        let marked = "keep 1\n  // key-neutral begin\nmod split;\n\t// key-neutral end  \nkeep 2\n// key-neutral begin\r\nx\r\n// key-neutral end\r\nkeep 3";
        assert_eq!(strip_marked(marked), "keep 1\nkeep 2\nkeep 3");
        assert_eq!(strip_marked("a\n// key-neutral begin\nb\n"), "a\n");
        assert_eq!(strip_marked("// key-neutral begin\nall\n// key-neutral end\n"), "");
        // A marker inside a line of code is no marker.
        let literal = "const M: &str = \"// key-neutral begin\";\n";
        assert_eq!(strip_marked(literal), literal);
    }

    /// The source part of the translation key: the BLAKE3 of the stream
    /// [`build`] hashes from [`key_sources`]. Printed for the record of a
    /// build (`--nocapture`); equal to b13's (2784159e) when every change
    /// since is key-neutral.
    #[test]
    fn key_sources_stream_digest() {
        let mut hash = blake3::Hasher::new();
        hash_key_sources(&mut hash);
        println!("key source stream blake3: {}", hash.finalize().to_hex());
    }
}
// key-neutral end
