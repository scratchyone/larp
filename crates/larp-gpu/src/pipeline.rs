//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    builder_spilled: OnceLock<bool>,
    translated: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
    /// A mesh program's code cut to a pixel stage's inputs, by the BLAKE3
    /// of that stage's code ([`Shader::mesh_code_for`]).
    cuts: Mutex<HashMap<[u8; 32], Option<Arc<Vec<u8>>>>>,
    /// A mesh program's vertex split for a pixel stage, by the BLAKE3 of
    /// that stage's code ([`Shader::split_code`]).
    splits: Mutex<HashMap<[u8; 32], Option<Arc<crate::meshsplit::SplitCode>>>>,
    /// A mesh program's invariance class ([`Shader::mesh_class`]).
    mesh_class: OnceLock<u64>,
    /// Cached legacy `95bc573` `VSH1` host shader + cache key (loaded from disk at most once
    /// per unique shader, zero CPU translation).
    legacy_host: OnceLock<Option<(Arc<larp_shader::emit::HostShader>, [u8; 32])>>,
    legacy_quad_host: OnceLock<Option<(Arc<larp_shader::emit::HostShader>, [u8; 32])>>,
    /// Lazily constructed `Translated` wrapper for `legacy_host` (used only when serving a live
    /// old-gen `HostPipeline`, zero GCN->DXIL CPU translation).
    legacy_translated: OnceLock<Option<Arc<Translated>>>,
    legacy_quad_translated: OnceLock<Option<Arc<Translated>>>,
    /// The reload of the replacements ([`crate::shader_replace::Snapshot::changed_at`])
    /// the files `translated` was made with were at for this program.
    base_tag: std::sync::atomic::AtomicU64,
    /// Translations made again since `translated` because a reload changed
    /// this program's replacement, each with the reload it was made at, oldest
    /// first ([`Shader::current_translation`]). None is ever let go: a host
    /// pipeline's stage made from one holds it, and [`Shader::translated`]
    /// lends them out for as long as the shader lives.
    reloaded: Mutex<Vec<(u64, Option<Arc<Translated>>)>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// Every container seen for which `pick` holds.
pub(crate) fn shaders_where(pick: impl Fn(&Shader) -> bool) -> Vec<Arc<Shader>> {
    let shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders.as_ref().map_or_else(Vec::new, |all| all.values().filter(|s| pick(s)).cloned().collect())
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, bytes, blake3::hash(bytes))
}

/// `full` was computed from these bytes, not from a pipeline's short recorded name.
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                builder_spilled: OnceLock::new(),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                cuts: Mutex::new(HashMap::new()),
                splits: Mutex::new(HashMap::new()),
                mesh_class: OnceLock::new(),
                legacy_host: OnceLock::new(),
                legacy_quad_host: OnceLock::new(),
                legacy_translated: OnceLock::new(),
                legacy_quad_translated: OnceLock::new(),
                base_tag: std::sync::atomic::AtomicU64::new(0),
                reloaded: Mutex::new(Vec::new()),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`store_flags`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`store_flags`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`store_flags`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// The 32-byte `larp_pipeline::CacheKey` of this translation in the on-disk
    /// `shaders/` cache (used by `rolling` to recover old-gen DXIL in O(1)).
    pub(crate) cache_key: Option<[u8; 32]>,
    plan: OnceLock<Arc<host::Plan>>,
}

impl Translated {
    /// Returns the shared binding plan computed once for this translation.
    pub(crate) fn plan(&self) -> Arc<host::Plan> {
        Arc::clone(self.plan.get_or_init(|| Arc::new(host::Plan::of(self))))
    }
}

/// The split of the mesh program `container` for a pipeline whose pixel
/// stage's code is `pixel`: cut to what that stage reads
/// (`larp_shader::emit::translate_mesh_split`), or with `None` every output
/// kept (`larp_shader::emit::split_mesh_program`), which links with any pixel
/// stage as the uncut mesh program does. (`translate_mesh_split` with no
/// pixel stage is the split of a pipeline without one: no outputs but the
/// position's.)
pub(crate) fn split_record(container: &[u8], pixel: Option<&[u8]>) -> crate::meshsplit::SplitRecord {
    let split = match pixel {
        Some(pixel) => larp_shader::emit::translate_mesh_split(container, Some(pixel)),
        None => larp_shader::emit::split_mesh_program(container).map(|(_, split)| split),
    };
    match split {
        Ok(split) => crate::meshsplit::SplitRecord::Split(crate::meshsplit::SplitCode {
            vs: split.vs.dxil,
            cs: split.index_cs.dxil,
            lanes: split.lanes,
            max_prims: split.max_prims,
        }),
        Err(e) => crate::meshsplit::SplitRecord::Refused(e.to_string()),
    }
}

impl Shader {
    /// Raw console DXBC container bytes for this shader.
    pub(crate) fn container(&self) -> &[u8] {
        &self.container
    }

    /// Returns `true` if this shader's new-gen translation is already in RAM or cached on disk
    /// in `shaders/` (O(1), zero CPU translation).
    pub(crate) fn is_new_gen_cached(&self, quad: bool) -> bool {
        let in_ram = if quad {
            self.quad.get().is_some()
        } else {
            self.translated.get().is_some()
        };
        in_ram || crate::shader_cache::has_current_cached(&self.container, quad)
    }

    /// O(1) cached probe for this shader's legacy `95bc573` `HostShader` (with `shader_replace`
    /// applied). Reads from `shaders/` at most once per unique shader; never runs the translator.
    pub(crate) fn legacy_95bc573_host(
        &self,
        quad: bool,
    ) -> Option<(Arc<larp_shader::emit::HostShader>, [u8; 32])> {
        if self.hot_reloaded() {
            return None;
        }
        let cell = if quad {
            &self.legacy_quad_host
        } else {
            &self.legacy_host
        };
        cell.get_or_init(|| {
            let (mut h, key) =
                crate::shader_cache::legacy_95bc573_host_shader(&self.container, quad)?;
            let _ = crate::shader_replace::apply(&self.hash, self.stage, &mut h);
            Some((Arc::new(h), key))
        })
        .clone()
    }

    /// Lazily constructs a `Translated` wrapper from an old-gen `HostShader` without running
    /// the GCN->DXIL CPU translator (parses container `native_programs` only).
    pub(crate) fn translated_from_old_host(
        &self,
        host: larp_shader::emit::HostShader,
        cache_key: [u8; 32],
    ) -> Arc<Translated> {
        use larp_shader::{Container, FourCC};
        let programs = Container::parse(&self.container)
            .ok()
            .and_then(|c| c.part(FourCC::DXIL).and_then(|p| larp_shader::native_programs(p.data).ok()))
            .unwrap_or_default();
        if self.stage == "compute" {
            let _ = self
                .builder_spilled
                .set(programs.iter().any(larp_shader::spill::is_spilled));
        }
        Arc::new(native_half(host, programs, Some(cache_key)))
    }

    /// Cached `Translated` wrapper for `legacy_95bc573_host` (zero GCN->DXIL CPU translation).
    pub(crate) fn legacy_95bc573_translated(&self, quad: bool) -> Option<Arc<Translated>> {
        if self.hot_reloaded() {
            return None;
        }
        let cell = if quad {
            &self.legacy_quad_translated
        } else {
            &self.legacy_translated
        };
        cell.get_or_init(|| {
            let (h, key) = self.legacy_95bc573_host(quad)?;
            Some(self.translated_from_old_host((*h).clone(), key))
        })
        .clone()
    }
    /// Returns whether this compute shader has a spilled user-data table
    /// (indicating the console's ray-tracing structure builder).
    pub(crate) fn is_builder_spilled(&self) -> bool {
        *self.builder_spilled.get_or_init(|| {
            use larp_shader::{Container, FourCC};
            if self.stage != "compute" {
                return false;
            }
            let Ok(c) = Container::parse(&self.container) else {
                return false;
            };
            c.part(FourCC::DXIL)
                .and_then(|part| larp_shader::native_programs(part.data).ok())
                .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
        })
    }

    /// Whether its translation was asked for (made, or found not to translate).
    pub(crate) fn was_translated(&self) -> bool {
        self.translated.get().is_some()
    }

    /// Whether a reload has changed this program's replacement since the
    /// start (`crate::shader_replace::commit`): no older translator's code
    /// stands in for its pipelines (`host::HostPipeline::new_with_mode`).
    pub(crate) fn hot_reloaded(&self) -> bool {
        crate::shader_replace::generation() != 0
            && crate::shader_replace::current().changed_at(&self.hash, self.stage) != 0
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once. After a reload changed its replacement, the
    /// translation made with the replacement in use now
    /// ([`Shader::current_translation`]).
    pub(crate) fn translated(&self) -> Option<&Translated> {
        if crate::shader_replace::generation() == 0 {
            return self.base_translated();
        }
        self.current_translation().map(|(t, _)| t)
    }

    /// The translation with the replacements in use now, and the shared
    /// translation it is when it was made again after a reload (none: the
    /// first one, [`Shader::base_translated`]), for a host pipeline's stage to
    /// hold ([`host::Stage::translated`]). `None` if the program does not
    /// translate with them.
    pub(crate) fn current_translation(&self) -> Option<(&Translated, Option<Arc<Translated>>)> {
        use std::sync::atomic::Ordering::SeqCst;
        if crate::shader_replace::generation() == 0 {
            return self.base_translated().map(|t| (t, None));
        }
        let snap = crate::shader_replace::current();
        let want = snap.changed_at(&self.hash, self.stage);
        if self.translated.get().is_none() || self.base_tag.load(SeqCst) >= want {
            let base = self.base_translated();
            if self.base_tag.load(SeqCst) >= want {
                return base.map(|t| (t, None));
            }
        }
        let mut reloaded = self.reloaded.lock().unwrap_or_else(|e| e.into_inner());
        let made = match reloaded.iter().rev().find(|(tag, _)| *tag >= want) {
            Some((_, made)) => made.clone(),
            None => {
                let made = self.make_translation(&snap).map(Arc::new);
                reloaded.push((want, made.clone()));
                made
            }
        };
        drop(reloaded);
        let made = made?;
        // SAFETY: the `Arc` is also in `self.reloaded`, which only grows and
        // lives as long as `self`: the translation outlives the borrow.
        let t = unsafe { &*Arc::as_ptr(&made) };
        Some((t, Some(made)))
    }

    /// The translation made on first use, with the replacements in use then:
    /// what a host pipeline's stage made from it reads whatever reloads come
    /// since.
    pub(crate) fn base_translated(&self) -> Option<&Translated> {
        timed(&self.translated, || {
            let snap = crate::shader_replace::current();
            self.base_tag
                .store(snap.changed_at(&self.hash, self.stage), std::sync::atomic::Ordering::SeqCst);
            self.make_translation(&snap)
        })
    }

    /// Translates the program, with its replacement in `snap` in place of its code.
    fn make_translation(&self, snap: &crate::shader_replace::Snapshot) -> Option<Translated> {
        let spill_cell = (self.stage == "compute").then_some(&self.builder_spilled);
        let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
        let mut done = translate(&self.container, false, spill_cell);
        drop(zone);
        // A program that does not translate, with a replacement whose interface is made
        // from the console layout (`shader_replace::without_translation`).
        let mut without = false;
        if let Err(e) = &done
            && let Some(t) = untranslated(snap, &self.container, &self.hash, self.stage, spill_cell)
        {
            tracing::debug!(
                stage = self.stage,
                hash = %self.hash,
                error = %e,
                "shader: does not translate, its replacement is used without a translation"
            );
            done = Ok(t);
            without = true;
        }
        // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
        // translated (`.dxil`), by the hash crash reports name it with
        if let Some(dir) = larp_core::switch::var_os("LARP_SHADER_SAVE") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let stem = format!("{}.{}", self.hash, self.stage);
            let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
            if let Ok(t) = &done {
                let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
            }
        }
        // Our own code for the program in place of the translation's, its bindings the
        // translation's (`shader_replace`); after the save, which keeps the translator's
        // output.
        match &mut done {
            Ok(t) => {
                let applied = crate::shader_replace::apply_in(snap, &self.hash, self.stage, &mut t.host);
                t.replaced = applied.is_some();
                if t.replaced {
                    t.cache_key = None;
                }
                if without && applied.is_none() {
                    done = Err("it does not translate, and its replacement was refused".to_owned());
                }
            }
            Err(_) => crate::shader_replace::untranslated_in(snap, &self.hash, self.stage),
        }
        if let Ok(t) = &done {
            crate::halves::translated(&self.hash, self.stage, &t.host);
            #[cfg(feature = "diagnostics")]
            if let [made, left] = t.host.lds_meetings
                && made + left > 0
            {
                use std::sync::atomic::Ordering::Relaxed;
                LDS_MEETINGS[0].fetch_add(1, Relaxed);
                LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                tracing::debug!(
                    hash = %self.hash,
                    made,
                    left,
                    "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                     since they met"
                );
            }
            KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        match &done {
            Ok(t) => tracing::trace!(
                stage = self.stage,
                hash = %self.hash,
                user_data = t.host.user_data.len(),
                samplers = t.host.samplers.len(),
                "shader: translated"
            ),
            // One of the title's known ones (#81): counted, and said in one line for all.
            Err(e) if known::harmless(self.stage, &self.hash, e) => {
                tracing::debug!(
                    stage = self.stage,
                    hash = %self.hash,
                    error = %e,
                    "shader: does not translate, its pipelines' draws are dropped (known, harmless, see #81)"
                );
                known::met();
            }
            Err(e) => tracing::warn!(
                stage = self.stage,
                hash = %self.hash,
                error = %e,
                "shader: does not translate, its pipelines' draws are dropped"
            ),
        }
        if let Some(e) = larp_shader::emit::live_quads_fell_back() {
            tracing::debug!(
                hash = %self.hash,
                error = %e,
                "killed lanes: leave at the kill in this program, which does not translate with them going on \
                 with their quad"
            );
        }
        #[cfg(feature = "diagnostics")]
        if done.is_ok() && self.stage == "pixel" {
            let kills = larp_shader::emit::live_quad_kills(&self.container);
            if kills > 0 {
                use std::sync::atomic::Ordering::Relaxed;
                LIVE_QUADS[0].fetch_add(1, Relaxed);
                LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
            }
        }
        #[cfg(feature = "diagnostics")]
        if done.is_ok() {
            use std::sync::atomic::Ordering::Relaxed;
            for (k, n) in larp_shader::emit::lane_reads(&self.container).into_iter().enumerate() {
                if n > 0 {
                    LANE_READS[2 * k].fetch_add(1, Relaxed);
                    LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                }
            }
        }
        done.ok()
    }

    /// The quad mask variant as made, whatever reloads came since: what a
    /// host pipeline's stage made from it reads ([`host::Stage::translated`]).
    pub(crate) fn quad_made(&self) -> Option<&Translated> {
        self.quad.get().and_then(Option::as_ref)
    }

    /// A mesh program's code for a pipeline whose pixel stage's code is
    /// `pixel` (`None`: no pixel stage) when its translation declares more
    /// vertex and primitive output than D3D12 allows a mesh shader (32 KiB):
    /// the translation cut to what that pixel stage reads
    /// (`larp_shader::emit::translate_mesh_for`), made once per pixel stage.
    /// None (the translation's own code) for other programs, for one whose
    /// code is a replacement's, and for a cut that does not translate.
    pub(crate) fn mesh_code_for(&self, pixel: Option<&[u8]>) -> Option<Arc<Vec<u8>>> {
        let t = self.translated()?;
        if self.stage != "mesh" || t.replaced || !larp_shader::emit::mesh_outputs_over_limit(&t.host.dxil) {
            return None;
        }
        let key = *blake3::hash(pixel.unwrap_or_default()).as_bytes();
        let mut cuts = self.cuts.lock().unwrap_or_else(|e| e.into_inner());
        cuts.entry(key)
            .or_insert_with(|| {
                let _zone = larp_tracy::zone!("shader translation (mesh outputs cut)", "{}", self.hash);
                match larp_shader::emit::translate_mesh_for(&self.container, pixel) {
                    Ok(h) => {
                        tracing::debug!(hash = %self.hash, "mesh outputs over 32 KiB: cut to the pixel stage's inputs");
                        Some(Arc::new(h.dxil))
                    }
                    Err(e) => {
                        tracing::warn!(hash = %self.hash, error = %e, "mesh outputs over 32 KiB: the cut does not translate");
                        None
                    }
                }
            })
            .clone()
    }

    /// [`Self::mesh_class`] if it is known already (no translation).
    pub(crate) fn known_mesh_class(&self) -> Option<u64> {
        self.mesh_class.get().copied()
    }

    /// A mesh program's invariance class (`crate::meshsplit::mesh_only`):
    /// the key of the computation of its position and depth outputs
    /// (`larp_shader::emit::mesh_position_class`), so programs that compute
    /// the same position bits (a depth pre-pass's and the pass after it) are
    /// drawn the same way; its own hash when that has no key. Made once, and
    /// kept on the disk beside the pipeline cache (`crate::meshsplit::cache_path`).
    pub(crate) fn mesh_class(&self) -> u64 {
        *self.mesh_class.get_or_init(|| {
            let program = *blake3::hash(&self.container).as_bytes();
            let path = crate::meshsplit::cache_path("class", &program, None);
            if let Some(bytes) = path.as_deref().and_then(crate::meshsplit::cache_read)
                && let Ok(class) = <[u8; 8]>::try_from(bytes.as_slice())
            {
                crate::meshsplit::FOUND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return u64::from_le_bytes(class);
            }
            let _zone = larp_tracy::zone!("shader translation (mesh position class)", "{}", self.hash);
            let class = match larp_shader::emit::mesh_position_class(&self.container) {
                Some(key) => u64::from_le_bytes(key[..8].try_into().expect("8 bytes")),
                None => crate::meshsplit::class_of(&self.hash),
            };
            if let Some(path) = path {
                crate::meshsplit::cache_write(&path, &class.to_le_bytes());
            }
            class
        })
    }

    /// A mesh program's vertex split for a pipeline whose pixel stage's code
    /// is `pixel` (`larp_shader::emit::translate_mesh_split`): kept in memory
    /// per pixel stage and on the disk beside the pipeline cache
    /// (`crate::meshsplit::cache_path`), so a split is translated once ever.
    /// None for other stages, for a replacement's code, and for a program
    /// the split refuses (the reason is counted and logged once).
    pub(crate) fn split_code(&self, pixel: Option<&[u8]>) -> Option<Arc<crate::meshsplit::SplitCode>> {
        use crate::meshsplit::SplitRecord;
        let t = self.translated()?;
        if self.stage != "mesh" || t.replaced {
            return None;
        }
        let pixel_key = *blake3::hash(pixel.unwrap_or_default()).as_bytes();
        let mut splits = self.splits.lock().unwrap_or_else(|e| e.into_inner());
        splits
            .entry(pixel_key)
            .or_insert_with(|| {
                let program = *blake3::hash(&self.container).as_bytes();
                let path = crate::meshsplit::cache_path("split", &program, Some(&pixel_key));
                let kept = path.as_deref().and_then(crate::meshsplit::cache_read).and_then(|b| SplitRecord::decode(&b));
                let record = match kept {
                    Some(record) => {
                        crate::meshsplit::FOUND.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        record
                    }
                    None => {
                        let _zone = larp_tracy::zone!("shader translation (mesh vertex split)", "{}", self.hash);
                        let record = split_record(&self.container, pixel);
                        if let Some(path) = &path {
                            crate::meshsplit::cache_write(path, &record.encode());
                        }
                        record
                    }
                };
                match record {
                    SplitRecord::Split(code) => {
                        crate::meshsplit::translated(&self.hash, Ok(()));
                        Some(Arc::new(code))
                    }
                    SplitRecord::Refused(why) => {
                        crate::meshsplit::refused(&self.hash, &why);
                        None
                    }
                }
            })
            .clone()
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        // A reload that gave the program a replacement since its variant was made.
        if self.stage == "pixel" && crate::shader_replace::generation() != 0 && self.translated()?.replaced {
            return None;
        }
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.translated()?.replaced {
                    if self.stage == "pixel" {
                        tracing::warn!(
                            hash = %self.hash,
                            "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                             mask are drawn whole"
                        );
                    }
                    return None;
                }
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&self.container, true, None);
                drop(zone);
                match done {
                    Ok(t) => {
                        let first = depth_first(&self.container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let host = match larp_shader::emit::quad_mask_ps(&first.translated()?.host.dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        cache_key: None,
        plan: OnceLock::new(),
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        container: Vec::new(),
        builder_spilled: OnceLock::new(),
        translated,
        quad: OnceLock::new(),
        cuts: Mutex::new(HashMap::new()),
        splits: Mutex::new(HashMap::new()),
        mesh_class: OnceLock::new(),
        legacy_host: OnceLock::new(),
        legacy_quad_host: OnceLock::new(),
        legacy_translated: OnceLock::new(),
        legacy_quad_translated: OnceLock::new(),
        base_tag: std::sync::atomic::AtomicU64::new(0),
        reloaded: Mutex::new(Vec::new()),
    }))
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(
    snap: &crate::shader_replace::Snapshot,
    container: &[u8],
    hash: &str,
    stage: &str,
    builder_spilled: Option<&OnceLock<bool>>,
) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    if let Some(cell) = builder_spilled {
        let _ = cell.set(programs.iter().any(larp_shader::spill::is_spilled));
    }
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation_in(snap, hash, stage, native)?;
    Some(native_half(host, programs, None))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
fn translate(
    container: &[u8],
    quad_masked: bool,
    builder_spilled: Option<&OnceLock<bool>>,
) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    if let Some(cell) = builder_spilled {
        let _ = cell.set(programs.iter().any(larp_shader::spill::is_spilled));
    }
    let (host, cache_key) = if quad_masked {
        crate::shader_cache::host_shader_quad_masked_with_key(container)?
    } else {
        crate::shader_cache::host_shader_with_key(container)?
    };
    Ok(native_half(host, programs, cache_key))
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(
    host: larp_shader::emit::HostShader,
    programs: Vec<larp_shader::NativeProgram>,
    cache_key: Option<[u8; 32]>,
) -> Translated {
    use larp_shader::HwStage;
    let (mut stores, mut stores_by_address, mut stores_images) = if programs.is_empty() {
        (true, true, true)
    } else {
        (false, false, false)
    };
    for program in &programs {
        if stores && stores_by_address && stores_images {
            break;
        }
        let (s, a, i) = store_flags(program);
        stores |= s;
        stores_by_address |= a;
        stores_images |= i;
    }
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated {
        host,
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        replaced: false,
        cache_key,
        plan: OnceLock::new(),
    }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    let [shader] = shaders else { return false };
    shader.is_builder_spilled()
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Classifies a console program's store capabilities in a single GFX10 decode pass:
/// `(stores, stores_by_address, stores_images)`. Unknown/undecodable programs or indirect
/// jumps fail closed (`true`). Scratch stores never count as buffer or address stores.
fn store_flags(program: &larp_shader::NativeProgram) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true, true);
    };
    let (mut stores, mut by_address, mut images) = (false, false, false);
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => {
                if name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")) {
                    stores = true;
                }
            }
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                if name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")) {
                    stores = true;
                    by_address = true;
                }
            }
            Encoding::Mimg => {
                if name.is_none_or(|n| n.contains("store") || n.contains("atomic")) {
                    images = true;
                }
            }
            Encoding::Sop1 => {
                if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    stores = true;
                    by_address = true;
                }
            }
            _ => {}
        }
        if stores && by_address && images {
            break;
        }
    }
    (stores, by_address, images)
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline(this: This) -> Option<Arc<host::HostPipeline>> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// [`host_pipeline`] through a recording's cache ([`make::ReadyCache`]):
/// the host pipeline lent out of slot `.0`, to give back with
/// [`give_back_host_pipeline`].
#[inline]
pub(crate) fn host_pipeline_cached(this: This, cache: &mut make::ReadyCache) -> Option<(usize, Arc<host::HostPipeline>)> {
    if this.is_null() {
        return None;
    }
    cache.take(&pipeline(this).host)
}

/// A made title pipeline over `host` for the command-stream benchmark
/// (`crate::draw`'s `command_bench`): its host pipeline answers every
/// look-up at once. Never released.
#[cfg(test)]
pub(crate) fn bench_title_pipeline(host: Arc<host::HostPipeline>) -> This {
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        shaders: Vec::new(),
        bound: std::sync::atomic::AtomicBool::new(true),
        host: make::made_for_bench(host),
        quad: OnceLock::new(),
        builder: false,
    });
    Box::into_raw(pipeline).cast()
}

/// A stage translated as `host` says, for the command-stream benchmark.
#[cfg(test)]
pub(crate) fn bench_stage(stage: &'static str, hash: &str, param: u32, host: larp_shader::emit::HostShader) -> host::Stage {
    let translated = Translated {
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: (stage == "compute").then_some([64, 1, 1]),
        replaced: false,
        cache_key: None,
        plan: OnceLock::new(),
        host,
    };
    let plan = translated.plan();
    let user_data = translated.host.user_data_dwords();
    let shader = Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Vec::new(),
        builder_spilled: OnceLock::new(),
        translated: OnceLock::from(Some(translated)),
        quad: OnceLock::new(),
        cuts: Mutex::new(HashMap::new()),
        splits: Mutex::new(HashMap::new()),
        mesh_class: OnceLock::new(),
        legacy_host: OnceLock::new(),
        legacy_quad_host: OnceLock::new(),
        legacy_translated: OnceLock::new(),
        legacy_quad_translated: OnceLock::new(),
        base_tag: std::sync::atomic::AtomicU64::new(0),
        reloaded: Mutex::new(Vec::new()),
    });
    host::Stage {
        shader,
        user_data: (user_data > 0).then_some((param, user_data)),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        walks_listed: false,
        heap_structures: false,
        quad: false,
        override_translated: None,
        plan,
    }
}

/// [`host_pipeline`] for a draw through a recording's cache
/// ([`make::ReadyCache::take`]): the same answer, lent out of slot `.0`, to
/// give back with [`give_back_host_pipeline`]. A hit takes the pipeline's
/// use tick, as a dispatch's does, so a pipeline only ever drawn stays
/// fresh to eviction and reaches the drawn rolling-upgrade tier (larp#1712).
#[inline]
pub(crate) fn host_pipeline_drawn(this: This, cache: &mut make::ReadyCache) -> Option<(usize, Arc<host::HostPipeline>)> {
    if this.is_null() {
        return None;
    }
    cache.take(&pipeline(this).host)
}

/// Gives back what [`host_pipeline_cached`] lent.
#[inline]
pub(crate) fn give_back_host_pipeline(cache: &mut make::ReadyCache, at: usize, made: Arc<host::HostPipeline>) {
    cache.give_back(at, made);
}

/// Non-blocking peek of a title pipeline's host pipeline: returns `Some` only
/// if it is already made, without queuing, waiting, or advancing ask/drop
/// tracking. Used by read-only draw probes so a single draw call never invokes
/// [`make::ready`] twice before `prepare`.
pub(crate) fn peek_host_pipeline(this: This) -> Option<Arc<host::HostPipeline>> {
    if this.is_null() {
        return None;
    }
    make::peek(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline(this: This) -> Option<Arc<host::HostPipeline>> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// For a quad-masked draw with a title pipeline whose host pipeline is not
/// made yet: starts its quad mask variant on a worker before the drawing
/// thread waits for the base pipeline ([`make::ask_ahead`]), so both are made
/// side by side instead of serially. Uses `GraphicsState::quad_mask_needs_variant`
/// to avoid speculative builds when `mask` enables all samples (`Quad::Whole`)
/// or disables every pixel (`Quad::Pixels(0)`).
pub(crate) fn quad_pipeline_ahead(this: This, mask: u64) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.builder || make::is_made(&p.host) {
        return;
    }
    let Some(graphics) = p.host.graphics.as_deref() else {
        return;
    };
    if !graphics.quad_mask_needs_variant(mask) {
        return;
    }
    make::ask_ahead(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))));
}

/// The "under" variant of a title pipeline's host pipeline: its shaders and
/// state but for its blend, which leaves only the factor it gives what lies
/// under (`host::under_blend`), and its one target, of `format`
/// (`host::GraphicsState::under_variant`). Drawn over a target cleared to
/// one, it is what the pipeline leaves of what lies under its draw, in one
/// draw. Made on a thread of its own at the first ask; `None` while it is
/// being made, or where it cannot be (said once with the reason).
pub(crate) fn under_pipeline(
    this: This,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> Option<Arc<host::HostPipeline>> {
    /// The variant once made (`None`: it cannot be).
    #[derive(Default)]
    struct Made(OnceLock<Option<Arc<host::HostPipeline>>>);
    // SAFETY: D3D12 objects are free-threaded; the host pipeline is only
    // read once set.
    unsafe impl Send for Made {}
    // SAFETY: as above.
    unsafe impl Sync for Made {}
    /// By title pipeline (what it is made from, kept so its address is
    /// not another's), with the target format.
    static UNDER: Mutex<Vec<(Arc<make::Pending>, i32, Arc<Made>)>> = Mutex::new(Vec::new());
    const KEPT: usize = 8;
    if this.is_null() {
        return None;
    }
    let base = &pipeline(this).host;
    let made = {
        let mut kept = UNDER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, made)) = kept.iter().find(|(p, f, _)| Arc::ptr_eq(p, base) && *f == format.0) {
            return made.0.get().cloned().flatten();
        }
        if kept.len() >= KEPT {
            kept.remove(0);
        }
        let made: Arc<Made> = Arc::default();
        kept.push((base.clone(), format.0, made.clone()));
        made
    };
    let base = base.clone();
    let spawned = std::thread::Builder::new().name("larp under pipeline".into()).spawn(move || {
        let variant = base.graphics().and_then(|g| g.under_variant(format));
        let built = variant.as_ref().and_then(|g| host::HostPipeline::new(base.shaders(), Some(g), false));
        match (&variant, &built) {
            (None, _) => tracing::warn!(
                shaders = ?base.shaders(),
                state = base.graphics().map_or("", |g| g.describe()),
                "pipeline: no under variant (its blend gives what lies under no factor of the source alone, or it \
                 draws into several targets or samples)"
            ),
            (Some(_), None) => tracing::warn!(shaders = ?base.shaders(), "pipeline: its under variant was refused"),
            (Some(_), Some(_)) => tracing::info!(shaders = ?base.shaders(), "pipeline: under variant made"),
        }
        let _ = made.0.set(built.map(Arc::new));
    });
    if let Err(error) = spawned {
        tracing::warn!(%error, "pipeline: the under variant's thread could not start");
    }
    None
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Rolling upgrades of drawn pipelines, for the performance panel: those
/// upgraded and those queued so far; none while the rolling path is off or
/// has queued none.
pub(crate) fn rolling_progress() -> Option<[u64; 2]> {
    use std::sync::atomic::Ordering::Relaxed;
    let m = &rolling::METRICS;
    let queued = m.drawn_queued.load(Relaxed);
    (rolling::enabled() && queued > 0).then(|| [m.drawn_upgraded.load(Relaxed), queued])
}

/// Rolling upgrades of all pipelines so far: swapped in, queued, and of
/// those swapped in the live ones replaced (the profile key's retrospective).
pub(crate) fn rolling_totals() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let m = &rolling::METRICS;
    [m.total_upgraded.load(Relaxed), m.total_queued.load(Relaxed), m.live_swapped.load(Relaxed)]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = larp_core::switch::var("LARP_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: `subobject_end` checked that the 24-byte shader
            // subobject fits in `desc.stream`, with its `Bytecode` at +8.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
mod created;
pub(crate) mod host;
mod known;
pub(crate) mod library;
pub(crate) mod hotreload;
mod make;
pub(crate) use make::ReadyCache;
mod manifest;
mod probe;
mod rolling;
pub(crate) mod samplers;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`larp_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

pub use make::configure_graphics_pipeline_residency;

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The pipeline cache's folder, if any (where `crate::meshsplit` keeps splits too).
pub(crate) fn cache_dir() -> Option<&'static std::path::PathBuf> {
    blobs::dir()
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`).
pub fn holding_input() -> bool {
    make::holding_input()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// The detour that calls [`wait_until_all_made`] is placed
/// (`make::render_phases_hooked`).
pub fn render_phases_hooked() {
    make::render_phases_hooked();
}

pub use host::run_blob_compiler;

/// Whether the pipeline RAM fix (isolated compute blob compilation during
/// precompilation, bounded resident PSO LRU cache, and bounded blob writer
/// queue) is enabled. Defaults to on; `LARP_PIPELINE_RAM_FIX=0` (or
/// `false`/`off`) restores the previous behavior.
pub(crate) fn ram_fix_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_ram_fix(larp_core::switch::var("LARP_PIPELINE_RAM_FIX").ok().as_deref()))
}

pub(crate) fn parse_ram_fix(raw: Option<&str>) -> bool {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "false" | "off" | "no") => false,
        _ => true,
    }
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`larp_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`larp_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`larp_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}

#[cfg(test)]
mod stream_tests {
    use super::{PIPELINE_IIDS, StreamDesc, create_stream, release, subobject_data_size, subobject_end};

    #[test]
    fn create_stream_reads_unaligned_shader_bytecode_without_ub() {
        // Place a 24-byte vertex shader subobject (kind = 1, empty Bytecode at +8)
        // at unaligned offsets (+1 and +4) inside an aligned backing buffer.
        #[repr(align(8))]
        struct Backing([u8; 32]);

        for offset in [1usize, 4usize] {
            let mut backing = Backing([0u8; 32]);
            let subobject = &mut backing.0[offset..offset + 24];
            subobject[0..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader

            let desc = StreamDesc { size: 24, stream: subobject.as_ptr() };
            let mut out = std::ptr::null();
            let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out);
            assert_eq!(hr, 0, "offset {offset}: expected S_OK");
            assert!(!out.is_null());
            assert_eq!(release(out), 0);
        }
    }

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        // Blend (336 padded, 332 read) and sample description (16 padded,
        // 12 read) may omit their final 4-byte alignment tail.
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));

        // Rasterizer's 48 bytes are its 4-byte type plus 44-byte data, not
        // trailing padding; other subobjects have no optional tail either.
        assert_eq!(subobject_data_size(10, 48), 48);
        assert_eq!(subobject_data_size(9, 8), 8);
        assert_eq!(subobject_end(0, 48, 48, 48), Some(48));
        assert_eq!(subobject_end(0, 8, 8, 8), Some(8));
        assert_eq!(subobject_end(8, 8, 8, 16), Some(16));

        // Partial padding is not enough to start another subobject.
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 336, 332, 335), None);
        assert_eq!(subobject_end(0, 336, 332, 331), None);
        assert_eq!(subobject_end(0, 16, 12, 13), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);

        // Checked arithmetic still rejects wrapped offsets and ends.
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
        assert_eq!(subobject_end(usize::MAX - 3, 8, 4, usize::MAX), None);
    }

    #[test]
    fn store_flags_classifies_instructions_in_single_pass() {
        let program = |words: &[u32]| larp_shader::NativeProgram {
            stage: larp_shader::HwStage::Cs,
            wave64: true,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: larp_shader::native::StageIo::default(),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let endpgm = 0xBF81_0000_u32;
        assert_eq!(super::store_flags(&program(&[endpgm])), (false, false, false));

        // SMEM s_scratch_store_dword (op 0x15): scratch stores never count.
        let smem_scratch = [(0x3Du32 << 26) | (0x15 << 18), 0, endpgm];
        assert_eq!(super::store_flags(&program(&smem_scratch)), (false, false, false));

        // MUBUF buffer_store_dword (op 0x1c): buffer store only.
        let mubuf_store = [(0x38u32 << 26) | (0x1c << 18), 0, endpgm];
        assert_eq!(super::store_flags(&program(&mubuf_store)), (true, false, false));

        // GLOBAL global_store_dword_addtid (op 0x17, seg=2): buffer + address store.
        let global_store = [(0x37u32 << 26) | (0x17 << 18) | (2 << 14), 0, endpgm];
        assert_eq!(super::store_flags(&program(&global_store)), (true, true, false));

        // MIMG image_store (op 0x08): image store only.
        let image_store = [(0x3Cu32 << 26) | (0x08 << 18), 0, endpgm];
        assert_eq!(super::store_flags(&program(&image_store)), (false, false, true));

        // SOP1 s_setpc_b64 (op 0x20): indirect jump sets buffer + address stores.
        let indirect_jump = [(0x17Du32 << 23) | (0x20 << 8), endpgm];
        assert_eq!(super::store_flags(&program(&indirect_jump)), (true, true, false));

        // Invalid/truncated instruction stream fails closed.
        let mut bad = program(&[]);
        bad.code = vec![0xFF, 0xFF];
        assert_eq!(super::store_flags(&bad), (true, true, true));
    }
}
