use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use larp_pipeline::Cache;
use larp_shader::emit::{HostShader, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

use super::*;
use crate::pipeline::blobs::parse_hex_key_16;

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static NONCE: AtomicU64 = AtomicU64::new(0);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = NONCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("larp-rolling-{tag}-{}-{stamp}-{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sample_host_shader(stage: HwStage, dxil: &[u8], uav_slots: &[u8]) -> HostShader {
    HostShader {
        stage,
        dxil: dxil.to_vec(),
        user_data: vec![UserData {
            index: 0,
            slot: 2,
            root: RootType::Constants,
            dword: 0,
        }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: vec![0],
        root_srvs: vec![1],
        root_uavs: uav_slots.to_vec(),
        root_indexed_views: vec![RootIndexedView {
            table_slot: 3,
            constant_slot: 0,
            constant_dword: 4,
            byte_offset: 16,
            shift: 2,
        }],
        half_views: vec![(3, 8)],
        half_accesses: 1,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: vec![(3, 0)],
        table_cbvs: Vec::new(),
    }
}

fn stage_abi_of(shader: &HostShader, threads: Option<[u32; 3]>) -> StageAbi<'_> {
    StageAbi {
        stage: shader.stage,
        user_data: &shader.user_data,
        root_cbvs: &shader.root_cbvs,
        root_srvs: &shader.root_srvs,
        root_uavs: &shader.root_uavs,
        root_indexed_views: &shader.root_indexed_views,
        half_views: &shader.half_views,
        half_accesses: shader.half_accesses,
        slot_views: &shader.slot_views,
        table_cbvs: &shader.table_cbvs,
        threads,
        stores: !shader.root_uavs.is_empty(),
        stores_by_address: false,
        stores_images: false,
        quad: false,
    }
}

/// Synthetic compiled PSO representing one generation of a pipeline, used to
/// exercise Layer 1 content-addressed hits, Layer 2 rolling fallback, ABI
/// rejection, legacy 95bc573 migration, and atomic `Arc` live swap under Wine.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FakePso {
    plib_name: String,
    dxil: Vec<u8>,
    gen_tag: &'static str,
}

/// In-memory simulation of `.plib` + `FallbackIndex` + `shaders/` `Cache` +
/// live `Arc<FakePso>` map matching the exact runtime protocol in `host.rs` & `make.rs`.
struct RollingHarness {
    plib: HashMap<String, FakePso>,
    fallback: FallbackIndex,
    shader_cache: Cache,
    live_map: HashMap<[u8; 16], Arc<FakePso>>,
    recompiles: usize,
    content_hits: usize,
    fallback_hits: usize,
    legacy_95bc573_hits: usize,
    abi_refused: usize,
    upgrade_queue: Vec<([u8; 16], bool)>, // (pending_key, is_drawn)
}

impl RollingHarness {
    fn new(root: &Path) -> Self {
        let shader_cache = Cache::open(root.join("shaders")).unwrap();
        let fallback = FallbackIndex::open(Some(root.join("plib")));
        Self {
            plib: HashMap::new(),
            fallback,
            shader_cache,
            live_map: HashMap::new(),
            recompiles: 0,
            content_hits: 0,
            fallback_hits: 0,
            legacy_95bc573_hits: 0,
            abi_refused: 0,
            upgrade_queue: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_or_fallback(
        &mut self,
        pending_key: [u8; 16],
        kind: &str,
        domain: u8,
        root_blob: &[u8],
        state: &str,
        shader: &HostShader,
        shader_cache_key: [u8; 32],
        threads: Option<[u32; 3]>,
        gen_tag: &'static str,
        rolling_enabled: bool,
        is_drawn: bool,
        legacy_95bc573_probe: Option<(&[u8], [u8; 32], [u8; 32])>, // (container, build_95bc573, rules)
    ) -> (Arc<FakePso>, bool) {
        let new_name = content_pso_name(kind, root_blob, &[&shader.dxil], state);
        let new_abi = compute_pipeline_abi_hash(
            kind,
            root_blob,
            state,
            false,
            false,
            &[stage_abi_of(shader, threads)],
        );

        // Layer 1: Content-addressed hit (exact emitted DXIL + root + PSO desc).
        if let Some(hit) = self.plib.get(&new_name).cloned() {
            self.content_hits += 1;
            self.fallback.record(
                pending_key,
                FallbackEntry {
                    plib_name: parse_hex_key_16(&new_name).unwrap(),
                    abi_hash: new_abi,
                    domain,
                    stage_shader_keys: vec![shader_cache_key],
                },
            );
            let arc = Arc::new(hit);
            self.live_map.insert(pending_key, Arc::clone(&arc));
            return (arc, false);
        }

        // Layer 2: ABI-guarded rolling fallback.
        if rolling_enabled {
            let mut candidate: Option<(String, HostShader, [u8; 32], bool)> = None;
            match self.fallback.lookup(&pending_key, &new_abi) {
                FallbackLookup::Compatible(entry) => {
                    let old_name = entry.plib_name_hex();
                    if self.plib.contains_key(&old_name)
                        && let Some(old_key) = entry.stage_shader_keys.first()
                        && let Some(old_hs) =
                            crate::shader_cache::load_by_key_in(&self.shader_cache, old_key)
                    {
                        candidate = Some((old_name, old_hs, *old_key, false));
                    }
                }
                FallbackLookup::AbiMismatch { .. } => {
                    self.abi_refused += 1;
                }
                FallbackLookup::Missing => {
                    // First-jump legacy 95bc573 O(1) shader cache lookup.
                    if let Some((container, build_95bc573, rules)) = legacy_95bc573_probe
                        && let Some((old_hs, old_key)) =
                            crate::shader_cache::lookup_with_build_in(
                                &self.shader_cache,
                                "shader.dxil",
                                &build_95bc573,
                                false,
                                false,
                                &rules,
                                container,
                            )
                    {
                        let old_abi = compute_pipeline_abi_hash(
                            kind,
                            root_blob,
                            state,
                            false,
                            false,
                            &[stage_abi_of(&old_hs, threads)],
                        );
                        if old_abi == new_abi {
                            let old_name =
                                content_pso_name(kind, root_blob, &[&old_hs.dxil], state);
                            if self.plib.contains_key(&old_name) {
                                candidate = Some((old_name, old_hs, old_key, true));
                            }
                        } else {
                            self.abi_refused += 1;
                        }
                    }
                }
            }

            if let Some((old_name, old_hs, old_key, from_legacy)) = candidate {
                // Verify D3D12 Load*Pipeline invariant: old_dxil matches stored entry.
                let old_pso = self.plib.get(&old_name).unwrap().clone();
                assert_eq!(
                    old_pso.dxil, old_hs.dxil,
                    "D3D12 Load*Pipeline requires exact old-gen DXIL in descriptor"
                );
                if from_legacy {
                    self.legacy_95bc573_hits += 1;
                    self.fallback.record(
                        pending_key,
                        FallbackEntry {
                            plib_name: parse_hex_key_16(&old_name).unwrap(),
                            abi_hash: new_abi,
                            domain,
                            stage_shader_keys: vec![old_key],
                        },
                    );
                }
                self.fallback_hits += 1;
                self.upgrade_queue.push((pending_key, is_drawn));
                let arc = Arc::new(old_pso);
                self.live_map.insert(pending_key, Arc::clone(&arc));
                return (arc, true);
            }
        }

        // Synchronous compile (cold cache, ABI mismatch, or LARP_ROLLING_SHADERS=0).
        self.recompiles += 1;
        let compiled = FakePso {
            plib_name: new_name.clone(),
            dxil: shader.dxil.clone(),
            gen_tag,
        };
        self.plib.insert(new_name.clone(), compiled.clone());
        crate::shader_cache::store_for_test(&self.shader_cache, shader_cache_key, shader);
        self.fallback.record(
            pending_key,
            FallbackEntry {
                plib_name: parse_hex_key_16(&new_name).unwrap(),
                abi_hash: new_abi,
                domain,
                stage_shader_keys: vec![shader_cache_key],
            },
        );
        let arc = Arc::new(compiled);
        self.live_map.insert(pending_key, Arc::clone(&arc));
        (arc, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_background_upgrade(
        &mut self,
        pending_key: [u8; 16],
        kind: &str,
        domain: u8,
        root_blob: &[u8],
        state: &str,
        new_shader: &HostShader,
        new_shader_key: [u8; 32],
        threads: Option<[u32; 3]>,
        gen_tag: &'static str,
    ) -> Arc<FakePso> {
        let new_name = content_pso_name(kind, root_blob, &[&new_shader.dxil], state);
        let new_abi = compute_pipeline_abi_hash(
            kind,
            root_blob,
            state,
            false,
            false,
            &[stage_abi_of(new_shader, threads)],
        );
        self.recompiles += 1;
        let compiled = FakePso {
            plib_name: new_name.clone(),
            dxil: new_shader.dxil.clone(),
            gen_tag,
        };
        self.plib.insert(new_name.clone(), compiled.clone());
        crate::shader_cache::store_for_test(&self.shader_cache, new_shader_key, new_shader);
        self.fallback.record(
            pending_key,
            FallbackEntry {
                plib_name: parse_hex_key_16(&new_name).unwrap(),
                abi_hash: new_abi,
                domain,
                stage_shader_keys: vec![new_shader_key],
            },
        );
        let new_arc = Arc::new(compiled);
        // Atomic live swap: old Arc stays alive via refcount for any in-flight GPU frame.
        self.live_map.insert(pending_key, Arc::clone(&new_arc));
        new_arc
    }
}

#[test]
fn table_cbvs_change_only_the_abi_of_pipelines_that_have_them() {
    let shader = sample_host_shader(HwStage::Ps, b"ps", &[]);
    let hash = |s: &HostShader| compute_pipeline_abi_hash("graphics", b"root", "state", false, false, &[stage_abi_of(s, None)]);
    let plain = hash(&shader);
    // An empty list hashes nothing: every pipeline without the views keeps its hash.
    let mut same = shader.clone();
    same.table_cbvs = Vec::new();
    assert_eq!(hash(&same), plain);
    let mut with = shader.clone();
    with.table_cbvs = vec![(3, 8)];
    let a = hash(&with);
    assert_ne!(a, plain);
    with.table_cbvs = vec![(3, 16)];
    assert_ne!(hash(&with), a, "another place is another binding contract");
}

#[test]
fn kill_switch_parser_defaults_on_and_honors_zero_or_off() {
    assert!(parse_rolling_shaders(None));
    assert!(parse_rolling_shaders(Some("")));
    assert!(parse_rolling_shaders(Some("1")));
    assert!(parse_rolling_shaders(Some("on")));
    assert!(parse_rolling_shaders(Some("true")));
    assert!(!parse_rolling_shaders(Some("0")));
    assert!(!parse_rolling_shaders(Some(" 0 ")));
    assert!(!parse_rolling_shaders(Some("off")));
    assert!(!parse_rolling_shaders(Some(" OFF ")));
}

#[test]
fn layer1_content_addressed_hit_across_translator_version_change_with_zero_recompiles() {
    let scratch = Scratch::new("layer1");
    let mut h = RollingHarness::new(&scratch.0);
    let pk = [0x11; 16];
    let root_blob = b"root-sig-v1";
    let dxil = b"DXBC_IDENTICAL_SHADER_BYTECODE";
    let hs_v1 = sample_host_shader(HwStage::Ps, dxil, &[]);
    let key_v1 = *blake3::hash(b"translator_v1_shader_key").as_bytes();

    // Gen 1 cold compile populates `.plib`.
    let (pso1, stale1) = h.build_or_fallback(
        pk,
        "graphics",
        DOMAIN_GRAPHICS,
        root_blob,
        "state-A",
        &hs_v1,
        key_v1,
        None,
        "v1",
        true,
        true,
        None,
    );
    assert!(!stale1);
    assert_eq!(h.recompiles, 1);
    assert_eq!(pso1.gen_tag, "v1");

    // Gen 2: translator version + shader_cache key changed completely, but emitted DXIL is identical.
    let key_v2 = *blake3::hash(b"translator_v2_completely_different_sources").as_bytes();
    assert_ne!(key_v1, key_v2);
    let hs_v2 = sample_host_shader(HwStage::Ps, dxil, &[]);
    let (pso2, stale2) = h.build_or_fallback(
        pk,
        "graphics",
        DOMAIN_GRAPHICS,
        root_blob,
        "state-A",
        &hs_v2,
        key_v2,
        None,
        "v2",
        true,
        true,
        None,
    );
    assert!(!stale2, "identical emitted DXIL must not enter rolling upgrade");
    assert_eq!(h.recompiles, 1, "Layer 1 content-addressed hit must trigger 0 recompiles");
    assert_eq!(h.content_hits, 1);
    assert_eq!(pso2.plib_name, pso1.plib_name);
}

#[test]
fn layer2_rolling_upgrade_serves_old_gen_immediately_then_atomically_swaps_live_arc() {
    let scratch = Scratch::new("layer2");
    let mut h = RollingHarness::new(&scratch.0);
    let pk_drawn = [0x22; 16];
    let pk_tail = [0x33; 16];
    let root_blob = b"root-sig-mesh";

    // Gen 1 compiles both pipelines.
    let old_drawn = sample_host_shader(HwStage::Ms, b"DXBC_MESH_V1_DRAWN", &[]);
    let old_tail = sample_host_shader(HwStage::Ms, b"DXBC_MESH_V1_TAIL", &[]);
    let old_drawn_key = *blake3::hash(b"v1-drawn").as_bytes();
    let old_tail_key = *blake3::hash(b"v1-tail").as_bytes();
    h.build_or_fallback(
        pk_drawn,
        "mesh triangles",
        DOMAIN_GRAPHICS,
        root_blob,
        "mesh-state",
        &old_drawn,
        old_drawn_key,
        None,
        "v1",
        true,
        true,
        None,
    );
    h.build_or_fallback(
        pk_tail,
        "mesh triangles",
        DOMAIN_GRAPHICS,
        root_blob,
        "mesh-state",
        &old_tail,
        old_tail_key,
        None,
        "v1",
        true,
        false,
        None,
    );
    assert_eq!(h.recompiles, 2);

    // Gen 2: emitted DXIL changed under the SAME per-pipeline abi_hash.
    let new_drawn = sample_host_shader(HwStage::Ms, b"DXBC_MESH_V2_OPT_DRAWN", &[]);
    let new_tail = sample_host_shader(HwStage::Ms, b"DXBC_MESH_V2_OPT_TAIL", &[]);
    let new_drawn_key = *blake3::hash(b"v2-drawn").as_bytes();
    let new_tail_key = *blake3::hash(b"v2-tail").as_bytes();

    // Startup serves old-gen PSOs immediately with ZERO blocking recompiles!
    let (_served_tail, stale_tail) = h.build_or_fallback(
        pk_tail,
        "mesh triangles",
        DOMAIN_GRAPHICS,
        root_blob,
        "mesh-state",
        &new_tail,
        new_tail_key,
        None,
        "v2",
        true,
        false,
        None,
    );
    let (served_drawn, stale_drawn) = h.build_or_fallback(
        pk_drawn,
        "mesh triangles",
        DOMAIN_GRAPHICS,
        root_blob,
        "mesh-state",
        &new_drawn,
        new_drawn_key,
        None,
        "v2",
        true,
        true,
        None,
    );
    assert!(stale_tail && stale_drawn);
    assert_eq!(h.recompiles, 2, "startup must perform 0 blocking recompiles");
    assert_eq!(h.fallback_hits, 2);
    assert_eq!(served_drawn.gen_tag, "v1");

    // Simulate an in-flight GPU frame holding a cloned Arc to the old-gen PSO.
    let in_flight_frame_ref = Arc::clone(&served_drawn);
    assert_eq!(Arc::strong_count(&in_flight_frame_ref), 3); // served_drawn + live_map + in_flight

    // Prioritize drawn pipelines first before long-tail.
    h.upgrade_queue.sort_by_key(|&(_, is_drawn)| !is_drawn);
    assert_eq!(h.upgrade_queue[0], (pk_drawn, true));
    assert_eq!(h.upgrade_queue[1], (pk_tail, false));

    // Background worker finishes compiling new-gen drawn PSO and atomically swaps Arc.
    let upgraded = h.finish_background_upgrade(
        pk_drawn,
        "mesh triangles",
        DOMAIN_GRAPHICS,
        root_blob,
        "mesh-state",
        &new_drawn,
        new_drawn_key,
        None,
        "v2",
    );
    assert_eq!(upgraded.gen_tag, "v2");
    assert_eq!(h.live_map.get(&pk_drawn).unwrap().gen_tag, "v2");
    // In-flight frame still safely holds old-gen PSO until fence completes (zero UAF)!
    assert_eq!(in_flight_frame_ref.gen_tag, "v1");
    assert_eq!(Arc::strong_count(&in_flight_frame_ref), 2); // served_drawn + in_flight
    drop(served_drawn);
    assert_eq!(Arc::strong_count(&in_flight_frame_ref), 1);
}

#[test]
fn first_jump_imports_legacy_95bc573_cache_without_prior_fallback_index() {
    let scratch = Scratch::new("legacy95bc573");
    let mut h = RollingHarness::new(&scratch.0);
    let pk = [0x44; 16];
    let root_blob = b"root-sig-95bc573";
    let container = b"FAKE_CONSOLE_DXBC_CONTAINER_FOR_95BC573";
    let rules = [0x77; 32];

    // Simulate Rachel's existing windy cache written by bin-bb09b20 (95bc573 shaders):
    // NO rolling-fallback.bin exists yet — ONLY shaders/ (under 95bc573 build key) and .plib!
    let build_95bc573 =
        crate::shader_cache::legacy_95bc573_build_for_test(10_000, 999_999, 900_000, false, 127);
    let legacy_shader_key = crate::shader_cache::cache_key_for(
        "shader.dxil",
        &build_95bc573,
        false,
        false,
        &rules,
        container,
    );
    let legacy_hs = sample_host_shader(HwStage::Ps, b"DXBC_95BC573_ORIGINAL", &[]);
    crate::shader_cache::store_for_test(&h.shader_cache, legacy_shader_key, &legacy_hs);
    let legacy_plib_name = content_pso_name("graphics", root_blob, &[&legacy_hs.dxil], "gfx-state");
    h.plib.insert(
        legacy_plib_name.clone(),
        FakePso {
            plib_name: legacy_plib_name.clone(),
            dxil: legacy_hs.dxil.clone(),
            gen_tag: "95bc573",
        },
    );
    assert_eq!(h.fallback.len(), 0, "no rolling-fallback.bin before first jump");

    // Now boot Stage 2 (new DXIL from HOME-2577 bloat grinder, same per-pipeline abi_hash).
    let stage2_hs = sample_host_shader(HwStage::Ps, b"DXBC_STAGE2_BLOAT_GRINDER", &[]);
    let stage2_key = *blake3::hash(b"stage2-shader-key").as_bytes();
    let (served, used_old_gen) = h.build_or_fallback(
        pk,
        "graphics",
        DOMAIN_GRAPHICS,
        root_blob,
        "gfx-state",
        &stage2_hs,
        stage2_key,
        None,
        "stage2",
        true,
        true,
        Some((container, build_95bc573, rules)),
    );

    assert!(used_old_gen, "Stage 2 must boot off existing 95bc573 .plib PSO");
    assert_eq!(served.gen_tag, "95bc573");
    assert_eq!(h.recompiles, 0, "first jump from 95bc573 must perform 0 blocking recompiles");
    assert_eq!(h.legacy_95bc573_hits, 1);
    assert_eq!(
        h.fallback.len(),
        1,
        "discovered legacy 95bc573 entry must be indexed into rolling-fallback.bin"
    );
}

#[test]
fn per_pipeline_abi_hash_refuses_only_affected_pipelines_and_keeps_others_cached() {
    let scratch = Scratch::new("per-pipeline-abi");
    let mut h = RollingHarness::new(&scratch.0);
    let pk_compute = [0x55; 16];
    let pk_gfx = [0x66; 16];

    let cs_v1 = sample_host_shader(HwStage::Cs, b"DXBC_CS_V1", &[4]);
    let ps_v1 = sample_host_shader(HwStage::Ps, b"DXBC_PS_V1", &[]);
    let cs_v1_key = *blake3::hash(b"cs-v1").as_bytes();
    let ps_v1_key = *blake3::hash(b"ps-v1").as_bytes();

    // Gen 1 compiles compute + graphics pipelines.
    h.build_or_fallback(
        pk_compute,
        "compute",
        DOMAIN_COMPUTE,
        b"cs-root-v1",
        "",
        &cs_v1,
        cs_v1_key,
        Some([8, 8, 1]),
        "v1",
        true,
        true,
        None,
    );
    h.build_or_fallback(
        pk_gfx,
        "graphics",
        DOMAIN_GRAPHICS,
        b"gfx-root-v1",
        "gfx-state",
        &ps_v1,
        ps_v1_key,
        None,
        "v1",
        true,
        true,
        None,
    );
    assert_eq!(h.recompiles, 2);

    // Gen 2: ONLY compute changes its ABI (adds root UAV slot 5 + new root sig),
    // while graphics only changes DXIL under the SAME ABI!
    let cs_v2 = sample_host_shader(HwStage::Cs, b"DXBC_CS_V2", &[4, 5]);
    let ps_v2 = sample_host_shader(HwStage::Ps, b"DXBC_PS_V2", &[]);
    let cs_v2_key = *blake3::hash(b"cs-v2").as_bytes();
    let ps_v2_key = *blake3::hash(b"ps-v2").as_bytes();

    // Compute MUST refuse old-gen PSO and recompile synchronously!
    let (cs_served, cs_stale) = h.build_or_fallback(
        pk_compute,
        "compute",
        DOMAIN_COMPUTE,
        b"cs-root-v2",
        "",
        &cs_v2,
        cs_v2_key,
        Some([8, 8, 1]),
        "v2",
        true,
        true,
        None,
    );
    assert!(!cs_stale, "ABI-changed compute pipeline must NOT serve old-gen PSO");
    assert_eq!(cs_served.gen_tag, "v2");
    assert_eq!(h.abi_refused, 1);
    assert_eq!(h.recompiles, 3, "only ABI-changed pipeline recompiles synchronously");

    // Graphics pipeline's own abi_hash did NOT change -> STILL boots off old-gen PSO with 0 recompile!
    let (ps_served, ps_stale) = h.build_or_fallback(
        pk_gfx,
        "graphics",
        DOMAIN_GRAPHICS,
        b"gfx-root-v1",
        "gfx-state",
        &ps_v2,
        ps_v2_key,
        None,
        "v2",
        true,
        true,
        None,
    );
    assert!(ps_stale, "untouched graphics pipeline keeps rolling fallback");
    assert_eq!(ps_served.gen_tag, "v1");
    assert_eq!(h.recompiles, 3, "untouched graphics pipeline must NOT recompile synchronously");
}

#[test]
fn kill_switch_zero_restores_strict_synchronous_compilation() {
    let scratch = Scratch::new("killswitch");
    let mut h = RollingHarness::new(&scratch.0);
    let pk = [0x77; 16];
    let root_blob = b"root-sig-ks";

    let v1 = sample_host_shader(HwStage::Ps, b"DXBC_KS_V1", &[]);
    let v1_key = *blake3::hash(b"ks-v1").as_bytes();
    h.build_or_fallback(
        pk,
        "graphics",
        DOMAIN_GRAPHICS,
        root_blob,
        "state",
        &v1,
        v1_key,
        None,
        "v1",
        true,
        true,
        None,
    );
    assert_eq!(h.recompiles, 1);

    // Gen 2 with LARP_ROLLING_SHADERS=0 (`rolling_enabled = false`):
    // MUST bypass old-gen fallback and compile new DXIL synchronously!
    let v2 = sample_host_shader(HwStage::Ps, b"DXBC_KS_V2", &[]);
    let v2_key = *blake3::hash(b"ks-v2").as_bytes();
    let (served, stale) = h.build_or_fallback(
        pk,
        "graphics",
        DOMAIN_GRAPHICS,
        root_blob,
        "state",
        &v2,
        v2_key,
        None,
        "v2",
        false,
        true,
        None,
    );
    assert!(!stale, "LARP_ROLLING_SHADERS=0 must never serve stale old-gen PSO");
    assert_eq!(served.gen_tag, "v2");
    assert_eq!(h.recompiles, 2);
    assert_eq!(h.fallback_hits, 0);
    assert!(h.upgrade_queue.is_empty());
}

#[test]
fn fallback_index_persists_atomically_and_rejects_corruption() {
    let scratch = Scratch::new("persist");
    let idx = FallbackIndex::open(Some(scratch.0.clone()));
    let pk = [0xAA; 16];
    let entry = FallbackEntry {
        plib_name: [0xBB; 16],
        abi_hash: [0xCC; 16],
        domain: DOMAIN_GRAPHICS,
        stage_shader_keys: vec![[0x11; 32], [0x22; 32]],
    };
    idx.record(pk, entry.clone());
    assert!(idx.is_dirty());
    idx.flush();
    assert!(!idx.is_dirty());

    // Reopen from disk and verify exact round-trip + ABI guard.
    let reopened = FallbackIndex::open(Some(scratch.0.clone()));
    assert_eq!(
        reopened.lookup(&pk, &[0xCC; 16]),
        FallbackLookup::Compatible(entry)
    );
    assert_eq!(
        reopened.lookup(&pk, &[0xDD; 16]),
        FallbackLookup::AbiMismatch {
            stored_abi: [0xCC; 16]
        }
    );

    // Corrupt a byte in the file on disk -> decoder rejects cleanly instead of serving bad data.
    let file = scratch.0.join(FALLBACK_FILE);
    let mut bytes = fs::read(&file).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    assert!(decode_fallback_index(&bytes).is_err());
    fs::write(&file, &bytes).unwrap();
    let recovered = FallbackIndex::open(Some(scratch.0.clone()));
    assert_eq!(recovered.len(), 0);
}

#[test]
fn plib_compaction_keeps_disk_bounded_and_never_drops_live_psos() {
    let key = |n: u32| -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..4].copy_from_slice(&n.to_le_bytes());
        out
    };

    // 1. Healthy library (< 25% orphans): no compaction.
    let primary: HashSet<_> = (0..100).map(key).collect();
    let active: HashSet<_> = (0..85).map(key).collect();
    assert_eq!(
        compaction_decision(&primary, &HashSet::new(), &active, 10),
        CompactionPlan::None
    );

    // 2. Bloated library after rolling upgrades (>= 25% orphans and >= min_orphans):
    //    rotates primary -> prev.
    let active_after_upgrade: HashSet<_> = (0..70).map(key).collect();
    assert_eq!(
        compaction_decision(&primary, &HashSet::new(), &active_after_upgrade, 10),
        CompactionPlan::RotatePrimaryToPrev {
            orphans: 30,
            stored: 100
        }
    );

    // 3. While `.prev.plib` still holds an active PSO not yet copied to primary:
    //    NEVER delete `.prev.plib` or rotate again!
    let partial_primary: HashSet<_> = (0..69).map(key).collect();
    assert_eq!(
        compaction_decision(&partial_primary, &primary, &active_after_upgrade, 10),
        CompactionPlan::None
    );

    // 4. Once all active PSOs present in `.prev.plib` have migrated into primary:
    //    delete `.prev.plib` cleanly to reclaim 100% of dead/superseded disk space!
    let migrated_primary: HashSet<_> = (0..70).map(key).collect();
    assert_eq!(
        compaction_decision(&migrated_primary, &primary, &active_after_upgrade, 10),
        CompactionPlan::DeleteRedundantPrev
    );
}

#[test]
fn legacy_probe_hits_diagnostics_and_zero_rules_fallbacks() {
    let dir = std::env::temp_dir().join(format!("larp-legacy-probe-fallbacks-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let shader_cache = Cache::open(dir.join("shaders")).unwrap();
    let build = crate::shader_cache::legacy_95bc573_build_for_test(10_000, 999_999, 900_000, true, 127);

    // Case 1: Entry written by a `--features diagnostics` build (diagnostics=true) is found
    // even when probed unconditionally from any build.
    let container_diag = b"test-container-diag-shader";
    let rules_new = [0xABu8; 32];
    let hs_diag = sample_host_shader(HwStage::Cs, b"DXIL_DIAG_95BC573", &[0]);
    let key_diag = crate::shader_cache::cache_key_for(
        "shader.dxil",
        &build,
        true,
        true,
        &rules_new,
        container_diag,
    );
    crate::shader_cache::store_for_test(&shader_cache, key_diag, &hs_diag);
    let (got_hs, got_key) = crate::shader_cache::probe_legacy_host_shader_in(
        &shader_cache,
        &[build],
        "shader.dxil",
        true,
        &rules_new,
        container_diag,
    )
    .expect("must hit diagnostics=true legacy shader");
    assert_eq!(got_key, key_diag);
    assert_eq!(got_hs.dxil, hs_diag.dxil);

    // Case 2: Entry written by 95bc573 with `[0u8; 32]` rules is found even when Stage 2
    // added a new `by_hash.rs` rule (non-zero `rules_new`).
    let container_rule = b"test-container-uint-buffer-shader";
    let hs_rule = sample_host_shader(HwStage::Cs, b"DXIL_ZERO_RULES_95BC573", &[0]);
    let key_zero = crate::shader_cache::cache_key_for(
        "shader.dxil",
        &build,
        true,
        false,
        &[0u8; 32],
        container_rule,
    );
    crate::shader_cache::store_for_test(&shader_cache, key_zero, &hs_rule);
    let (got_hs2, got_key2) = crate::shader_cache::probe_legacy_host_shader_in(
        &shader_cache,
        &[build],
        "shader.dxil",
        true,
        &rules_new,
        container_rule,
    )
    .expect("must hit [0u8; 32] rules fallback when by_hash.rs rule changed");
    assert_eq!(got_key2, key_zero);
    assert_eq!(got_hs2.dxil, hs_rule.dxil);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn startup_old_gen_plib_hit_invokes_zero_new_gen_translations() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let dir = std::env::temp_dir().join(format!(
        "larp-zero-translate-startup-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let shader_cache = Cache::open(dir.join("shaders")).unwrap();

    let old_build = crate::shader_cache::legacy_95bc573_build_for_test(
        10_000, 999_999, 900_000, true, 127,
    );
    let new_build = [0xEEu8; 32];
    let rules = [0u8; 32];
    let container = b"test-container-zero-translate-startup";

    // Seed ONLY the old-gen 95bc573 VSH1 entry on disk (new-gen VSH1 is absent).
    let old_hs = sample_host_shader(HwStage::Cs, b"OLD_95BC573_DXIL", &[0]);
    let old_key = crate::shader_cache::cache_key_for(
        "shader.dxil",
        &old_build,
        true,
        false,
        &rules,
        container,
    );
    crate::shader_cache::store_for_test(&shader_cache, old_key, &old_hs);

    // Seed the old-gen PSO in the simulated .plib store.
    let root_blob = b"ROOT_BLOB_ZERO_TRANSLATE";
    let old_plib_name = content_pso_name("compute", root_blob, &[&old_hs.dxil], "");
    let mut plib: HashSet<String> = HashSet::new();
    plib.insert(old_plib_name.clone());

    let new_gen_translate_calls = AtomicUsize::new(0);

    // Simulate startup decision order in HostPipeline::new_with_mode:
    // 1. O(1) disk check for new-gen VSH1 (zero CPU translation).
    let new_cached = crate::shader_cache::has_current_cached_in(
        &shader_cache,
        "shader.dxil",
        &new_build,
        true,
        false,
        &rules,
        container,
    );
    assert!(!new_cached, "new-gen VSH1 must not be on disk yet");

    // 2. Immediately probe old-gen 95bc573 VSH1 + .plib WITHOUT calling new-gen translator.
    let served_from_plib = if !new_cached {
        if let Some((legacy_hs, _)) = crate::shader_cache::probe_legacy_host_shader_in(
            &shader_cache,
            &[old_build],
            "shader.dxil",
            true,
            &rules,
            container,
        ) {
            let name = content_pso_name("compute", root_blob, &[&legacy_hs.dxil], "");
            plib.contains(&name)
        } else {
            false
        }
    } else {
        false
    };
    if !served_from_plib {
        new_gen_translate_calls.fetch_add(1, Ordering::Relaxed);
    }

    assert!(served_from_plib, "must serve old-gen PSO from .plib on startup");
    assert_eq!(
        new_gen_translate_calls.load(Ordering::Relaxed),
        0,
        "new-gen CPU translator MUST NOT be invoked during startup when old-gen .plib hits"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rolling_concurrency_and_pace_defaults_and_clamping() {
    assert_eq!(parse_rolling_concurrency(None, 32), DEFAULT_ROLLING_CONCURRENCY);
    assert_eq!(DEFAULT_ROLLING_CONCURRENCY, 2);
    assert_eq!(parse_rolling_concurrency(None, 16), 2);
    assert_eq!(parse_rolling_concurrency(None, 6), 2);
    assert_eq!(parse_rolling_concurrency(None, 4), 2);
    assert_eq!(parse_rolling_concurrency(None, 3), 1);
    assert_eq!(parse_rolling_concurrency(None, 1), 1);
    assert_eq!(
        parse_rolling_concurrency(None, 12),
        default_rolling_concurrency(12)
    );
    assert_eq!(parse_rolling_concurrency(Some("0"), 32), 0);
    assert_eq!(parse_rolling_concurrency(Some("1"), 32), 1);
    assert_eq!(parse_rolling_concurrency(Some("2"), 32), 2);
    assert_eq!(
        parse_rolling_concurrency(Some("99"), 32),
        MAX_ROLLING_CONCURRENCY
    );
    assert_eq!(
        parse_rolling_concurrency(Some("bad"), 32),
        default_rolling_concurrency(32)
    );

    assert_eq!(DEFAULT_ROLLING_PACE_MS, 5);
    assert_eq!(parse_rolling_pace_ms(None), DEFAULT_ROLLING_PACE_MS);
    assert_eq!(parse_rolling_pace_ms(Some("0")), 0);
    assert_eq!(parse_rolling_pace_ms(Some("50")), 50);
    assert_eq!(parse_rolling_pace_ms(Some("250")), 250);
    assert_eq!(parse_rolling_pace_ms(Some("99999")), 5_000);
}

#[test]
fn rolling_upgrades_keep_plib_periodic_flushes_batched() {
    assert!(super::super::library::PERIODIC_FLUSH_MIN_STORES >= 256);
    assert!(super::super::library::PERIODIC_FLUSH_MAX_INTERVAL_MS >= 5 * 60 * 1000);
}
