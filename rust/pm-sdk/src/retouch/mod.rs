use super::*;
use crate::runtime::{default_vram_strategy, VramBudgetStrategy};
use pm_ai::retouch_endpoint::{RetouchEndpointModel, SourceRgb};
#[cfg(test)]
use pm_ai::retouch_endpoint::RetouchPreset;
use rayon::prelude::*;
use std::sync::Mutex;
use std::io::{Read, Seek, SeekFrom, Write};

pub(super) fn next_gpu_tag() -> u64 {
    crate::execution::next_artifact_id().expect("retouch material identity exhausted").0
}

mod dsp;
pub(crate) mod effect_pyramid;
mod features;
mod gpu_compose;
mod guards;
mod l3_transfer;
pub(crate) mod model_pool;
mod makeup_protect;
mod neutral_gray;
#[cfg(test)]
mod neutral_gray_sdk_tests;
mod params;
mod refiners;
mod registry;
mod request_cache;
pub(crate) use request_cache::{RequestCacheWriteStats, SparseDeltaPersistence};
mod snapshot;
pub(crate) mod sync_prebake;
#[cfg(feature = "wgpu-backend")]
mod export_cache;
mod render;
mod stages;
mod validation;
pub(crate) use validation::validate_strengths;
#[cfg(test)]
mod tests;

pub(crate) use dsp::fit_frame_to;
pub(crate) use features::{features_enabled_with_dir, validate_feature_geometry};
#[cfg(test)]
pub(crate) use l3_transfer::apply_neutral_gray_keep_texture;
#[cfg(test)]
use l3_transfer::transfer_l3_after_l2;
use l3_transfer::{
    apply_neutral_gray_keep_texture_with_source, crop_rgba_slice,
    transfer_l3_after_l2_slices,
};
pub(crate) use params::{
    degrees, degrees_with_dir, enabled_with_dir, l1_params, native_params,
    warp_delta_mask, without_retouch_model_params,
};
use params::{
    geometry_cache_key, l1_cache_key, non_face_l1_params, recipe_has_l3_grading, SparseSubParams,
};
pub(crate) use registry::stage_exec_pos;
pub(crate) use registry::{
    consolidate_disjoint_domain_batches, has_active_earlier_dep,
    is_tiled_stage, stage_domains, stage_warp_footprint, DomainMask, ExecKind, SkinMaskSlot,
    StageId, WarpZoneMask, COUNT, EXEC_ORDER, STAGE_SPECS,
};
#[cfg(test)]
pub(crate) use render::crop_frame;
#[cfg(test)]
pub(crate) use render::fit_frame;
pub(crate) use render::{full_preview, preview_dimensions};
use stages::*;

const CORE: u32 = 512;
// Keep pooling grids aligned and supply context beyond this fixed U-Net's receptive radius.
const HALO: u32 = 160;
const PREVIEW_EDGE: u32 = 2048;
pub(crate) const REGION_EDGE: u32 = 1536;
const L2_COMPOSED_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
const REGION_CACHE_LIMIT: usize = 16;
const FEATURE_DELTA_CACHE_LIMIT: usize = 64;
const TILED_BLOCK_CACHE_LIMIT: usize = 64;
const RAM_TILED_STAGE_MAX_BYTES: usize = 224 * 1024 * 1024;
const DELTA_MEMORY_BYTES: usize = 256 * 1024 * 1024;

#[cfg(test)]
const PRESETS: [RetouchPreset; COUNT] = {
    let mut out = [RetouchPreset::Blemish; COUNT];
    let mut i = 0;
    while i < COUNT {
        out[i] = STAGE_SPECS[i].preset;
        i += 1;
    }
    out
};

fn coarse_upstream_bucket(v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else if v <= 30.0 {
        20.0
    } else if v <= 60.0 {
        50.0
    } else if v <= 88.0 {
        75.0
    } else {
        100.0
    }
}

/// Unified upstream dependency signature for ANY stage (Tiled or ROI) derived purely from
/// `EXEC_ORDER` and `DomainMask` intersection.
#[cfg(test)]
fn feature_upstream_for_view(
    strengths: &[f32],
    wocan_keep: f32,
    stage: usize,
    view: View,
) -> Vec<f32> {
    feature_upstream_for_view_mode(strengths, wocan_keep, stage, view, false)
}

pub(super) fn feature_upstream_for_view_mode(
    strengths: &[f32],
    wocan_keep: f32,
    stage: usize,
    view: View,
    exact_settled: bool,
) -> Vec<f32> {
    let exact = matches!(view, View::Full) || exact_settled;
    let dom = stage_domains(stage);
    let stage_wrinkle = registry::is_wrinkle_v2_stage(stage);
    let mut up = Vec::new();
    for &earlier in &EXEC_ORDER {
        if earlier == stage {
            break;
        }
        if stage_wrinkle && registry::is_wrinkle_v2_stage(earlier) {
            continue;
        }
        if earlier >= strengths.len() || !stage_domains(earlier).intersects(dom) {
            continue;
        }
        let s = strengths[earlier];
        let val = if exact {
            s
        } else {
            coarse_upstream_bucket(s)
        };
        up.push(val);
        if earlier == StageId::Qyd.index() {
            let wk = if s > 0.0 {
                let w = wocan_keep.clamp(0.0, 1.0);
                if exact {
                    w
                } else {
                    (w * 10.0).round() / 10.0
                }
            } else {
                0.0
            };
            up.push(wk);
        }
    }
    up
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub(super) struct TiledBlockKey {
    pub(super) geom_key: String,
    pub(super) stage: usize,
    pub(super) upstream: Vec<u32>,
    pub(super) gx: u32,
    pub(super) gy: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct RamTiledStageKey {
    pub(super) geom_key: String,
    pub(super) slot: usize,
    pub(super) stage: usize,
    pub(super) upstream: Vec<u32>,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// Approximate endpoints must never be promoted to settled/exact materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
enum StageQuality {
    Exact,
    InteractiveApprox,
}

impl StageQuality {
    fn for_request(interactive: bool) -> Self {
        if interactive { Self::InteractiveApprox } else { Self::Exact }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
struct FeatureDeltaKey {
    geom_key: String,
    upstream: Vec<u32>,
    stage: usize,
    quality: StageQuality,
}

fn dependency_bits(upstream: &[f32]) -> Vec<u32> {
    upstream.iter().map(|v| v.to_bits()).collect()
}

fn feature_delta_key(
    geom_key: &str,
    strengths: &[f32; COUNT],
    wocan_keep: f32,
    stage: usize,
    quality: StageQuality,
) -> FeatureDeltaKey {
    let up = feature_upstream_for_view_mode(strengths, wocan_keep, stage, View::Preview, true);
    FeatureDeltaKey {
        geom_key: geom_key.to_string(),
        upstream: dependency_bits(&up),
        stage,
        quality,
    }
}

fn compose_sub_key(sub: SparseSubParams) -> [u32; 16] {
    let mut key = sub.cache_key();
    key[0] = sub.wocan_keep.clamp(0.0, 1.0).to_bits();
    key
}

#[derive(Clone, Copy)]
pub(crate) enum View {
    Preview,
    #[cfg_attr(not(test), allow(dead_code))]
    Comparison,
    Full,
    Region {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}

impl View {
    fn slot(self) -> usize {
        match self {
            Self::Preview => 0,
            Self::Full => 1,
            Self::Region { .. } => 2,
            Self::Comparison => 3,
        }
    }
}

fn preview_extent(w: u32, h: u32) -> (u32, u32) {
    let scale = (PREVIEW_EDGE as f64 / w.max(h) as f64).min(1.0);
    (
        ((w as f64 * scale).floor() as u32).max(1),
        ((h as f64 * scale).floor() as u32).max(1),
    )
}

pub(super) struct DraftL1L2Cache {
    pub(super) key: String,
    pub(super) strengths: [f32; COUNT],
    pub(super) sub_key: [u32; 16],
    pub(super) keep_tex_q: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) base_rgba: std::sync::Arc<Vec<u8>>,
    pub(super) l2_rgba: std::sync::Arc<Vec<u8>>,
}

/// Wave-2 bridge interface enabling `pm-gpu-engine` composite passes (`RetouchCompositePass`)
/// to upload sparse 512x512 feature delta atlases + masks directly onto GPU and bypass CPU
/// `sparse_deltas_from_cached` / `compose_sized_with_view` / L1-L3 roundtrips.
pub trait GpuDeltaAtlasBridge: Send + Sync {
    fn upload_stage_delta_atlas(
        &self,
        stage_id: &str,
        width: u32,
        height: u32,
        rgba_f32_deltas: &[f32],
        mask_f32: Option<&[f32]>,
    ) -> Result<()>;

    fn composite_viewport(
        &self,
        render_rect: pm_render_contract::ViewportRect,
        keep_texture: f32,
        apply_l3: bool,
    ) -> Result<pm_engine::Frame>;
}

pub(super) fn proven_noop_scope_digest(
    valid_rect: pm_render_contract::ViewportRect,
    halo: u32,
    expected_up: &[f32],
    geom_key: &str,
    stage: usize,
) -> u64 {
    let up_bits: Vec<u32> = expected_up.iter().map(|v| {
        if *v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
    }).collect();
    crate::structured_hash::structured_hash(&(
        valid_rect.x,
        valid_rect.y,
        valid_rect.width,
        valid_rect.height,
        halo,
        geom_key,
        stage,
        up_bits,
    ))
    .unwrap_or(0)
}

struct StashedPhotoRetouch {
    path: PathBuf,
    stamp: (u64, std::time::SystemTime),
    preview_cache: Option<Cache>,
    draft_cache: Option<DraftL1L2Cache>,
    preview_coverage: Option<[Option<pm_render_contract::StageCoverage>; COUNT]>,
    preview_l1: Option<AdjustParams>,
}

pub(crate) struct RetouchRuntime {
    models: [Arc<Mutex<Option<RetouchEndpointModel>>>; COUNT],
    model_lru: Vec<usize>,
    caches: [Option<Cache>; 4],
    region_caches: Vec<Cache>,
    feature_delta_cache: HashMap<FeatureDeltaKey, Vec<features::CachedFeatureDelta512>>,
    partial_feature_deltas: HashMap<FeatureDeltaKey, Vec<features::CachedFeatureDelta512>>,
    feature_delta_order: std::collections::VecDeque<FeatureDeltaKey>,
    pub(super) raw_wrinkles_512: HashMap<u64, Vec<f32>>,
    pub(super) tiled_block_cache: HashMap<TiledBlockKey, std::sync::Arc<Vec<f32>>>,
    pub(super) tiled_block_order: std::collections::VecDeque<TiledBlockKey>,
    pub(super) ram_tiled_stage_cache: HashMap<RamTiledStageKey, std::sync::Arc<Vec<f32>>>,
    pub(super) ram_tiled_stage_order: std::collections::VecDeque<RamTiledStageKey>,
    pub(super) ram_tiled_stage_bytes: usize,
    pub(super) draft_l1_l2_cache: Option<DraftL1L2Cache>,
    stage_coverages: HashMap<String, [Option<pm_render_contract::StageCoverage>; COUNT]>,
    l1_snapshots: HashMap<String, AdjustParams>,
    makeup_protect_masks: HashMap<String, (u64, Arc<Vec<f32>>)>,
    gpu_bridge: Option<Arc<dyn GpuDeltaAtlasBridge>>,
    photo_l2_lru: Vec<StashedPhotoRetouch>,
    vram_strategy: Arc<dyn VramBudgetStrategy>,
    last_model_digests: [Option<([u8; 32], Option<[u8; 32]>)>; COUNT],
    #[cfg(feature = "wgpu-backend")]
    export_accepted: Option<Box<RetouchRuntime>>,
    export_shared_models: [bool; COUNT],
}

impl Default for RetouchRuntime {
    fn default() -> Self {
        Self::with_strategy(default_vram_strategy())
    }
}

impl RetouchRuntime {
    pub(crate) fn with_strategy(vram_strategy: Arc<dyn VramBudgetStrategy>) -> Self {
        Self {
            models: std::array::from_fn(|_| Arc::new(Mutex::new(None))),
            model_lru: Vec::new(),
            caches: std::array::from_fn(|_| None),
            region_caches: Vec::new(),
            feature_delta_cache: HashMap::new(),
            partial_feature_deltas: HashMap::new(),
            feature_delta_order: std::collections::VecDeque::new(),
            raw_wrinkles_512: HashMap::new(),
            tiled_block_cache: HashMap::new(),
            tiled_block_order: std::collections::VecDeque::new(),
            ram_tiled_stage_cache: HashMap::new(),
            ram_tiled_stage_order: std::collections::VecDeque::new(),
            ram_tiled_stage_bytes: 0,
            draft_l1_l2_cache: None,
            stage_coverages: HashMap::new(),
            l1_snapshots: HashMap::new(),
            makeup_protect_masks: HashMap::new(),
            gpu_bridge: None,
            photo_l2_lru: Vec::new(),
            vram_strategy,
            last_model_digests: [None; COUNT],
            #[cfg(feature = "wgpu-backend")]
            export_accepted: None,
            export_shared_models: [false; COUNT],
        }
    }

    pub(crate) fn set_gpu_bridge(&mut self, bridge: Option<Arc<dyn GpuDeltaAtlasBridge>>) {
        self.gpu_bridge = bridge;
    }

    #[allow(dead_code)]
    pub(crate) fn gpu_bridge(&self) -> Option<&Arc<dyn GpuDeltaAtlasBridge>> {
        self.gpu_bridge.as_ref()
    }

    fn coverage_for(
        &self,
        cache_key: &str,
        stage: usize,
    ) -> Option<pm_render_contract::StageCoverage> {
        self.stage_coverages
            .get(cache_key)
            .and_then(|arr| arr.get(stage).copied().flatten())
    }

    fn set_coverage(
        &mut self,
        cache_key: &str,
        stage: usize,
        cov: Option<pm_render_contract::StageCoverage>,
    ) {
        if stage >= COUNT {
            return;
        }
        let arr = self
            .stage_coverages
            .entry(cache_key.to_string())
            .or_insert_with(|| std::array::from_fn(|_| None));
        arr[stage] = cov;
    }

    fn clear_cache_metadata(&mut self, cache_key: &str) {
        self.stage_coverages.remove(cache_key);
        self.l1_snapshots.remove(cache_key);
        self.makeup_protect_masks.remove(cache_key);
    }

    fn record_l1_snapshot(&mut self, cache_key: String, l1: AdjustParams) {
        self.l1_snapshots.insert(cache_key, l1);
    }

    fn stage_coverage_valid(
        &self,
        cache: &Cache,
        stage: usize,
        req_rect: pm_render_contract::ViewportRect,
        halo: u32,
        expected_up: &[f32],
    ) -> bool {
        match self.coverage_for(&cache.key, stage) {
            Some(pm_render_contract::StageCoverage::Complete) => true,
            Some(pm_render_contract::StageCoverage::Partial { covered_rect }) => {
                covered_rect.contains_rect(req_rect)
            }
            Some(pm_render_contract::StageCoverage::ProvenNoOp {
                valid_rect,
                scope_digest,
            }) => {
                valid_rect.contains_rect(req_rect)
                    && scope_digest
                        == proven_noop_scope_digest(
                            valid_rect,
                            halo,
                            expected_up,
                            &cache.geom_key,
                            stage,
                        )
            }
            None => true,
        }
    }

    /// Cascade-clear `stage` and every active/populated downstream stage in `EXEC_ORDER` whose
    /// `DomainMask` overlaps `stage_domains(stage)`, preventing `"stale downstream retouch endpoint"`.
    fn invalidate_stage_and_downstream(&mut self, view: View, stage: usize) {
        let pos = stage_exec_pos(stage);
        let dom = stage_domains(stage);
        let cache_key = {
            let Some(cache) = self.cache_mut(view) else {
                return;
            };
            cache.composed_l2 = None;
            cache.stages[stage] = None;
            for &later in EXEC_ORDER.get(pos + 1..).unwrap_or(&[]) {
                if registry::is_wrinkle_v2_stage(stage) && registry::is_wrinkle_v2_stage(later) {
                    continue;
                }
                if stage_domains(later).intersects(dom) {
                    cache.stages[later] = None;
                }
            }
            cache.key.clone()
        };
        if let Some(arr) = self.stage_coverages.get_mut(&cache_key) {
            arr[stage] = None;
            for &later in EXEC_ORDER.get(pos + 1..).unwrap_or(&[]) {
                if registry::is_wrinkle_v2_stage(stage) && registry::is_wrinkle_v2_stage(later) {
                    continue;
                }
                if stage_domains(later).intersects(dom) {
                    arr[later] = None;
                }
            }
        }
    }

    /// Invalidate cached outputs for one stage (and its downstream domain dependents) when its
    /// on-disk ONNX model digest changes, without evicting unrelated stages or L1/mask caches.
    pub(crate) fn invalidate_model_changed(&mut self, stage: usize) {
        self.invalidate_stage_and_downstream(View::Preview, stage);
        self.invalidate_stage_and_downstream(View::Comparison, stage);
        self.invalidate_stage_and_downstream(View::Full, stage);
        let pos = EXEC_ORDER.iter().position(|&s| s == stage).unwrap_or(EXEC_ORDER.len());
        let dom = stage_domains(stage);
        let mut affected = [false; COUNT];
        affected[stage] = true;
        for &later in EXEC_ORDER.get(pos + 1..).unwrap_or(&[]) {
            if registry::is_wrinkle_v2_stage(stage) && registry::is_wrinkle_v2_stage(later) {
                continue;
            }
            if stage_domains(later).intersects(dom) {
                affected[later] = true;
            }
        }
        for c in &mut self.region_caches {
            for (idx, &dirty) in affected.iter().enumerate() {
                if dirty {
                    c.stages[idx] = None;
                }
            }
            c.composed_l2 = None;
        }
        self.feature_delta_cache.retain(|k, _| !affected[k.stage]);
        self.feature_delta_order.retain(|k| !affected[k.stage]);
        self.partial_feature_deltas.retain(|k, _| !affected[k.stage]);
        self.tiled_block_cache.retain(|k, _| !affected[k.stage]);
        self.tiled_block_order.retain(|k| !affected[k.stage]);
        self.ram_tiled_stage_cache.retain(|k, v| {
            let keep = !affected[k.stage];
            if !keep {
                self.ram_tiled_stage_bytes =
                    self.ram_tiled_stage_bytes.saturating_sub(v.len().saturating_mul(4));
            }
            keep
        });
        self.ram_tiled_stage_order.retain(|k| !affected[k.stage]);
        if registry::is_wrinkle_v2_stage(stage) {
            self.raw_wrinkles_512.clear();
        }
        self.draft_l1_l2_cache = None;
    }

    pub(crate) fn set_vram_strategy(&mut self, strategy: Arc<dyn VramBudgetStrategy>) {
        self.vram_strategy = strategy;
        let max_sess = self.vram_strategy.max_resident_retouch_sessions();
        self.trim_resident_sessions(max_sess);
        self.enforce_resident_limit(true,self.vram_strategy.max_resident_cpu_retouch_sessions(),None);
        let lru_cap = self.vram_strategy.photo_l2_lru_capacity();
        while self.photo_l2_lru.len() > lru_cap {
            self.photo_l2_lru.remove(0);
        }
    }

    /// Invalidate only the currently open photo's L2 caches (e.g. when its AI analysis or DCP
    /// changes), preserving stashed L2 entries for other photos and loaded model sessions (`P1-5`).
    pub(crate) fn invalidate_active_photo_preserving_l2(&mut self) {
        self.partial_feature_deltas.clear();
        self.raw_wrinkles_512.clear();
        self.caches = std::array::from_fn(|_| None);
        self.region_caches.clear();
        self.feature_delta_cache.clear();
        self.feature_delta_order.clear();
        self.tiled_block_cache.clear();
        self.tiled_block_order.clear();
        self.ram_tiled_stage_cache.clear();
        self.ram_tiled_stage_order.clear();
        self.ram_tiled_stage_bytes = 0;
        self.draft_l1_l2_cache = None;
        self.stage_coverages.clear();
        self.l1_snapshots.clear();
        self.makeup_protect_masks.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.invalidate_active_photo_preserving_l2();
        self.photo_l2_lru.clear();
    }
    #[cfg(test)]
    pub(crate) fn has_stashed_photo(&self, path: &Path) -> bool {
        self.photo_l2_lru.iter().any(|e| e.path == path)
    }
    #[cfg(test)]
    pub(crate) fn has_active_preview_cache(&self) -> bool {
        self.caches[View::Preview.slot()].is_some()
    }
    #[cfg(test)]
    pub(crate) fn seed_test_preview_cache(&mut self, w: u32, h: u32) {
        self.caches[View::Preview.slot()] = Some(Cache {
            key: String::from("test"),
            geom_key: String::from("test"),
            mask_key: String::from("test"),
            non_face_l1_key: String::from("test"),
            origin: [0, 0],
            base: Frame {
                width: w,
                height: h,
                rgba: vec![128; (w as usize) * (h as usize) * 4],
                gpu_ms: 0.0,
                mip: 0,
            },
            stages: std::array::from_fn(|_| None),
            features: None,
            skin_masks: [None, None],
            composed_l2: None,
            base_rgb_f32: None,
            roi_inputs: HashMap::new(),
            roi_masks: HashMap::new(),
        });
    }

    /// Stash the outgoing photo's preview L2 cache into `photo_l2_lru` bounded by `max_stash_bytes`
    /// (`min(1 GiB, R / 32)`) and count capacity, without discarding other photos (`P1-5`).
    pub(crate) fn stash_outgoing_photo(
        &mut self,
        prev: Option<(PathBuf, (u64, std::time::SystemTime))>,
        max_stash_bytes: u64,
    ) {
        let lru_cap = self.vram_strategy.photo_l2_lru_capacity();
        if let Some((prev_path, prev_stamp)) = prev {
            let prev_preview = self.caches[View::Preview.slot()].take();
            let prev_draft = self.draft_l1_l2_cache.take();
            let prev_cov = prev_preview
                .as_ref()
                .and_then(|c| self.stage_coverages.remove(&c.key));
            let prev_l1 = prev_preview
                .as_ref()
                .and_then(|c| self.l1_snapshots.remove(&c.key));
            if prev_preview.is_some() && lru_cap > 0 && max_stash_bytes > 0 {
                self.photo_l2_lru.retain(|e| e.path != prev_path);
                self.photo_l2_lru.push(StashedPhotoRetouch {
                    path: prev_path,
                    stamp: prev_stamp,
                    preview_cache: prev_preview,
                    draft_cache: prev_draft,
                    preview_coverage: prev_cov,
                    preview_l1: prev_l1,
                });
                self.enforce_stash_budget(lru_cap, max_stash_bytes);
            }
        }
        self.invalidate_active_photo_preserving_l2();
    }

    /// Restore a matching stashed preview L2 cache after `analysis`, `dcp`, and `masks` are ready.
    pub(crate) fn restore_stashed_photo(
        &mut self,
        next_path: &Path,
        next_stamp: (u64, std::time::SystemTime),
    ) {
        if let Some(pos) = self
            .photo_l2_lru
            .iter()
            .position(|e| e.path == next_path && e.stamp == next_stamp)
        {
            let restored = self.photo_l2_lru.remove(pos);
            if let Some(c) = &restored.preview_cache {
                if let Some(cov) = restored.preview_coverage {
                    self.stage_coverages.insert(c.key.clone(), cov);
                }
                if let Some(l1) = restored.preview_l1 {
                    self.l1_snapshots.insert(c.key.clone(), l1);
                }
            }
            self.caches[View::Preview.slot()] = restored.preview_cache;
            self.draft_l1_l2_cache = restored.draft_cache;
        }
    }

    fn enforce_stash_budget(&mut self, lru_cap: usize, max_stash_bytes: u64) {
        while self.photo_l2_lru.len() > lru_cap {
            self.photo_l2_lru.remove(0);
        }
        let mut total_bytes: u64 = self
            .photo_l2_lru
            .iter()
            .map(estimate_stashed_entry_bytes)
            .sum();
        while total_bytes > max_stash_bytes && !self.photo_l2_lru.is_empty() {
            let removed = self.photo_l2_lru.remove(0);
            total_bytes = total_bytes.saturating_sub(estimate_stashed_entry_bytes(&removed));
        }
    }

    /// Per-photo L2 host-RAM cache switch: stash the outgoing photo's preview retouch
    /// stages (0 GPU VRAM) and restore the incoming photo's cached stages if previously
    /// edited, avoiding ONNX re-inference on filmstrip back-and-forth.
    #[allow(dead_code)]
    pub(crate) fn switch_photo(
        &mut self,
        prev: Option<(PathBuf, (u64, std::time::SystemTime))>,
        next_path: &Path,
        next_stamp: (u64, std::time::SystemTime),
    ) {
        let lru_cap = self.vram_strategy.photo_l2_lru_capacity();
        if let Some((prev_path, prev_stamp)) = prev {
            let prev_preview = self.caches[View::Preview.slot()].take();
            let prev_draft = self.draft_l1_l2_cache.take();
            let prev_cov = prev_preview
                .as_ref()
                .and_then(|c| self.stage_coverages.remove(&c.key));
            let prev_l1 = prev_preview
                .as_ref()
                .and_then(|c| self.l1_snapshots.remove(&c.key));
            if prev_preview.is_some() && lru_cap > 0 {
                self.photo_l2_lru.retain(|e| e.path != prev_path);
                while self.photo_l2_lru.len() >= lru_cap {
                    self.photo_l2_lru.remove(0);
                }
                self.photo_l2_lru.push(StashedPhotoRetouch {
                    path: prev_path,
                    stamp: prev_stamp,
                    preview_cache: prev_preview,
                    draft_cache: prev_draft,
                    preview_coverage: prev_cov,
                    preview_l1: prev_l1,
                });
            }
        }
        self.invalidate_active_photo_preserving_l2();
        if let Some(pos) = self
            .photo_l2_lru
            .iter()
            .position(|e| e.path == next_path && e.stamp == next_stamp)
        {
            let restored = self.photo_l2_lru.remove(pos);
            if let Some(c) = &restored.preview_cache {
                if let Some(cov) = restored.preview_coverage {
                    self.stage_coverages.insert(c.key.clone(), cov);
                }
                if let Some(l1) = restored.preview_l1 {
                    self.l1_snapshots.insert(c.key.clone(), l1);
                }
            }
            self.caches[View::Preview.slot()] = restored.preview_cache;
            self.draft_l1_l2_cache = restored.draft_cache;
        }
        // Release excess GPU ONNX sessions across photo switches to keep VRAM low.
        let keep = self.vram_strategy.trim_on_photo_switch_keep();
        self.trim_resident_sessions(keep);
    }

    fn insert_feature_delta(
        &mut self,
        key: FeatureDeltaKey,
        deltas: Vec<features::CachedFeatureDelta512>,
    ) {
        if let Some(pos) = self.feature_delta_order.iter().position(|k| k == &key) {
            self.feature_delta_order.remove(pos);
        }
        self.feature_delta_order.push_back(key.clone());
        self.feature_delta_cache.insert(key, deltas);
        while self.feature_delta_cache.len() > FEATURE_DELTA_CACHE_LIMIT {
            if let Some(evict) = self.feature_delta_order.pop_front() {
                self.feature_delta_cache.remove(&evict);
            } else {
                break;
            }
        }
    }

    fn retain_partial_features(&mut self,key:FeatureDeltaKey,deltas:Vec<features::CachedFeatureDelta512>) {
        if deltas.is_empty() {return;}
        self.partial_feature_deltas.insert(key,deltas);
        while self.partial_feature_deltas.len()>FEATURE_DELTA_CACHE_LIMIT {
            let key=self.partial_feature_deltas.keys().next().unwrap().clone();
            self.partial_feature_deltas.remove(&key);
        }
    }
    fn find_interactive_feature_delta(
        &self,
        geom_key: &str,
        stage: usize,
    ) -> Option<(FeatureDeltaKey, Vec<features::CachedFeatureDelta512>)> {
        self.feature_delta_order
            .iter()
            .rev()
            .find(|k| k.stage == stage && k.geom_key == geom_key)
            .and_then(|k| self.feature_delta_cache.get(k).map(|deltas| (k.clone(), deltas.clone())))
    }

    pub(super) fn insert_tiled_block(
        &mut self,
        key: TiledBlockKey,
        block: std::sync::Arc<Vec<f32>>,
    ) {
        if !self.tiled_block_cache.contains_key(&key) {
            self.tiled_block_order.push_back(key.clone());
        }
        self.tiled_block_cache.insert(key, block);
        while self.tiled_block_cache.len() > TILED_BLOCK_CACHE_LIMIT {
            if let Some(evict) = self.tiled_block_order.pop_front() {
                self.tiled_block_cache.remove(&evict);
            } else {
                break;
            }
        }
    }

    pub(super) fn get_ram_tiled_stage(&mut self, key: &RamTiledStageKey) -> Option<std::sync::Arc<Vec<f32>>> {
        let hit = self.ram_tiled_stage_cache.get(key).cloned()?;
        if let Some(pos) = self.ram_tiled_stage_order.iter().position(|k| k == key) {
            self.ram_tiled_stage_order.remove(pos);
            self.ram_tiled_stage_order.push_back(key.clone());
        }
        Some(hit)
    }

    pub(super) fn insert_ram_tiled_stage(&mut self, key: RamTiledStageKey, data: std::sync::Arc<Vec<f32>>) {
        let bytes = data.len().saturating_mul(4);
        if bytes == 0 || bytes > RAM_TILED_STAGE_MAX_BYTES {
            return;
        }
        if let Some(prev) = self.ram_tiled_stage_cache.remove(&key) {
            self.ram_tiled_stage_bytes =
                self.ram_tiled_stage_bytes.saturating_sub(prev.len().saturating_mul(4));
            self.ram_tiled_stage_order.retain(|k| k != &key);
        }
        self.ram_tiled_stage_order.push_back(key.clone());
        self.ram_tiled_stage_cache.insert(key, data);
        self.ram_tiled_stage_bytes = self.ram_tiled_stage_bytes.saturating_add(bytes);
        while self.ram_tiled_stage_bytes > RAM_TILED_STAGE_MAX_BYTES {
            if let Some(evict) = self.ram_tiled_stage_order.pop_front() {
                if let Some(removed) = self.ram_tiled_stage_cache.remove(&evict) {
                    self.ram_tiled_stage_bytes =
                        self.ram_tiled_stage_bytes.saturating_sub(removed.len().saturating_mul(4));
                }
            } else {
                break;
            }
        }
    }

    /// Read residency without blocking the document lock behind a background session load.
    fn model_residency(&self,index:usize)->Option<bool> {
        let slot=self.models[index].try_lock().ok()?;
        let model=slot.as_ref().filter(|model|model.session_loaded())?;
        Some(model.execution_provider()==Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu))
    }
    fn enforce_resident_limit(&mut self,cpu:bool,limit:usize,protected:Option<usize>) {
        loop {
            let count=self.model_lru.iter().filter(|&&i|self.model_residency(i)==Some(cpu)).count();
            if count<=limit {break;}
            let Some(position)=self.model_lru.iter().position(|&i|Some(i)!=protected && !self.export_shared_models[i] && self.model_residency(i)==Some(cpu)) else {break;};
            let index=self.model_lru[position];let slot=self.models[index].clone();
            let Ok(mut model)=slot.try_lock() else {break;};
            if let Some(model)=model.as_mut() {model.unload_session();}
            self.model_lru.remove(position);
        }
    }
    /// Heavy GPU tools trim GPU sessions only; host sessions keep their independent budget.
    pub(crate) fn trim_resident_sessions(&mut self, max_keep: usize) {
        self.enforce_resident_limit(false,max_keep,None);
    }

    fn touch_model(&mut self, index: usize) {
        if let Some(pos) = self.model_lru.iter().position(|&i| i == index) {
            self.model_lru.remove(pos);
        }
        self.model_lru.push(index);
        // Only trim legacy unpooled CPU slots here; GPU eviction is coordinated exclusively
        // by `RetouchModelPool`'s reentrant LRU reclaim hook registered on `GlobalGpuBudgetCoordinator`.
        self.enforce_resident_limit(
            true,
            self.vram_strategy
                .max_resident_cpu_retouch_sessions()
                .clamp(1, COUNT),
            Some(index),
        );
    }

    fn cache_mut(&mut self, view: View) -> Option<&mut Cache> {
        match view {
            View::Region { .. } => self.region_caches.last_mut(),
            _ => self.caches[view.slot()].as_mut(),
        }
    }
}

struct Cache {
    key: String,
    geom_key: String,
    mask_key: String,
    non_face_l1_key: String,
    origin: [u32; 2],
    base: Frame,
    stages: [Option<Stage>; COUNT],
    features: Option<features::Context>,
    skin_masks: [Option<Pixels>; 2],
    composed_l2: Option<([f32; COUNT], [u32; 16], u32, Vec<u8>)>,
    /// Materialized `base` flat RGB f32 buffer for fast zero-dep ROI cropping & unified cascade.
    base_rgb_f32: Option<Vec<f32>>,
    /// Shared resized ROI RGB inputs `(rect, edge) -> SourceRgb` for zero-dependency stages.
    roi_inputs: HashMap<([u32; 4], usize), Arc<SourceRgb>>,
    /// Shared ROI semantic masks + pixel gates (geometry/mask invariant within this Cache).
    roi_masks: HashMap<features::RoiMaskKey, Arc<features::CachedRoiMask>>,
}

pub(super) struct SparseDeltaPatch {
    pub(super) rect: [u32; 4],
    pub(super) delta: Vec<f32>,
    pub(super) body_mask: Option<Vec<f32>>,
    /// Pretarsal `卧蚕` protection weight in `[0, 1]` for dynamic `retouch_wocan_keep` preservation.
    pub(super) wocan_mask: Option<Vec<f32>>,
    /// Interleaved `[blemish_m, acne_m, spot_m]` tri-mask (`3 * W * H`) for multi-head blemish stage.
    pub(super) multihead_masks: Option<Vec<f32>>,
    /// High-frequency skin texture detail (`orig - blur(orig, sigma=1.6)`, `3 * W * H`) for texture keep.
    pub(super) high_freq_rgb: Option<Vec<f32>>,
}

pub(in crate::retouch) struct Gpu512Batch {
    pub(in crate::retouch) full_roi_rects: Vec<[u32; 4]>,
    pub(in crate::retouch) deltas: Vec<features::CachedFeatureDelta512>,
}

enum StageData {
    Full(Pixels),
    Sparse(Vec<SparseDeltaPatch>),
    Gpu512(Gpu512Batch),
}

struct Stage {
    upstream: Vec<f32>,
    quality: StageQuality,
    data: StageData,
    gpu_tag: u64,
}

impl Stage {
    #[cfg(test)]
    fn new(upstream: Vec<f32>, data: StageData) -> Self {
        Self::with_quality(upstream, data, StageQuality::Exact)
    }

    fn with_quality(upstream: Vec<f32>, data: StageData, quality: StageQuality) -> Self {
        Self {
            upstream,
            quality,
            data,
            gpu_tag: next_gpu_tag(),
        }
    }
}

#[cfg(test)]
fn stage_upstream(strengths: &[f32], stage: usize) -> &[f32] {
    if stage < 3 {
        &strengths[..stage.min(strengths.len())]
    } else {
        &strengths[..3.min(strengths.len())]
    }
}

enum Pixels {
    Memory(std::sync::Arc<Vec<f32>>),
    Disk { file: fs::File, len: usize },
}

impl Pixels {
    fn new(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(4)
            .context("retouch delta extent overflow")?;
        if bytes <= DELTA_MEMORY_BYTES {
            return Ok(Self::Memory(std::sync::Arc::new(vec![0.0; len])));
        }
        let file = tempfile::tempfile().context("create large retouch endpoint cache")?;
        file.set_len(bytes as u64)
            .context("allocate retouch endpoint cache")?;
        Ok(Self::Disk { file, len })
    }

    fn len(&self) -> usize {
        match self {
            Self::Memory(v) => v.len(),
            Self::Disk { len, .. } => *len,
        }
    }

    fn write(&mut self, offset: usize, values: &[f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "retouch delta write outside extent"
        );
        match self {
            Self::Memory(v) => std::sync::Arc::get_mut(v)
                .context("cannot write a committed shared retouch endpoint")?[offset..offset + values.len()]
                .copy_from_slice(values),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                file.write_all(&bytes)
                    .context("write retouch endpoint cache")?;
            }
        }
        Ok(())
    }

    fn read(&mut self, offset: usize, values: &mut [f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "retouch delta read outside extent"
        );
        match self {
            Self::Memory(v) => values.copy_from_slice(&v[offset..offset + values.len()]),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let mut bytes = vec![0; values.len() * 4];
                file.read_exact(&mut bytes)
                    .context("read retouch endpoint cache")?;
                for (v, b) in values.iter_mut().zip(bytes.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        Ok(())
    }
}

fn ensure_base_rgb_f32(cache: &mut Cache) -> bool {
    let w = cache.base.width as usize;
    let h = cache.base.height as usize;
    let len = w.saturating_mul(h).saturating_mul(3);
    if len == 0 || len.saturating_mul(4) > DELTA_MEMORY_BYTES {
        cache.base_rgb_f32 = None;
        return false;
    }
    if cache.base_rgb_f32.as_ref().is_some_and(|b| b.len() == len) {
        return true;
    }
    let mut rgb = vec![0.0f32; len];
    let inv = 1.0f32 / 255.0;
    const CHUNK_PX: usize = 8192;
    rgb.par_chunks_mut(CHUNK_PX * 3)
        .zip(cache.base.rgba.par_chunks(CHUNK_PX * 4))
        .for_each(|(dst_chunk, src_chunk)| {
            for (dst, src) in dst_chunk.chunks_exact_mut(3).zip(src_chunk.chunks_exact(4)) {
                dst[0] = src[0] as f32 * inv;
                dst[1] = src[1] as f32 * inv;
                dst[2] = src[2] as f32 * inv;
            }
        });
    cache.base_rgb_f32 = Some(rgb);
    true
}

fn ensure_composed_l2(
    cache: &mut Cache,
    strengths: [f32; COUNT],
    sub: SparseSubParams,
    keep_texture: f32,
    view: View,
    strict_upstream: bool,
) -> Result<Vec<u8>> {
    let sub_key = compose_sub_key(sub);
    let keep_tex_q = (keep_texture.clamp(0.0, 1.0) * 1000.0).round() as u32;
    if let Some((cached_strengths, cached_sub, cached_kt, cached_rgba)) = &cache.composed_l2 {
        if *cached_strengths == strengths
            && *cached_sub == sub_key
            && *cached_kt == keep_tex_q
            && cached_rgba.len() == cache.base.rgba.len()
        {
            return Ok(cached_rgba.clone());
        }
    }
    let has_mem_base = ensure_base_rgb_f32(cache);
    let composed = if has_mem_base {
        let mut rgb = cache.base_rgb_f32.as_ref().unwrap().clone();
        let cw = cache.base.width as usize;
        let ch = cache.base.height as usize;
        let ng_idx = StageId::NeutralGray.index();
        let lk_idx = StageId::Lk.index();
        let cw_idx = StageId::Cw.index();
        let mut face_skin_modified = false;
        let mut makeup_restored = false;

        for &stage_idx in &EXEC_ORDER {
            let degree = strengths[stage_idx];
            if degree != 0.0 {
                let pre_ng_rgb = if stage_idx == ng_idx
                    && keep_texture > 0.501
                    && has_active_earlier_dep(ng_idx, &strengths)
                {
                    Some(rgb.clone())
                } else {
                    None
                };
                apply_single_stage_mem(
                    &mut rgb,
                    cw,
                    stage_idx,
                    &mut cache.stages[stage_idx],
                    &mut cache.skin_masks,
                    &strengths,
                    sub,
                    view,
                    strict_upstream,
                )?;
                if stage_domains(stage_idx).intersects(DomainMask::FACE_SKIN)
                    && stage_idx != cw_idx
                {
                    face_skin_modified = true;
                }
                if stage_idx == ng_idx && (keep_texture - 0.5).abs() > 1e-3 {
                    let face_mask = match cache.skin_masks[SkinMaskSlot::FaceSkin.index()].as_ref() {
                        Some(Pixels::Memory(v)) => Some(v.as_slice()),
                        _ => None,
                    };
                    apply_neutral_gray_keep_texture_with_source(
                        &mut rgb,
                        &cache.base.rgba,
                        pre_ng_rgb.as_deref(),
                        face_mask,
                        cw,
                        ch,
                        degree,
                        keep_texture,
                    );
                }
            }
            if stage_idx == lk_idx && face_skin_modified && !makeup_restored {
                if let Some(ctx) = cache.features.as_ref() {
                    makeup_protect::apply_global_makeup_restore(
                        &mut rgb,
                        &cache.base.rgba,
                        cw,
                        ch,
                        ctx,
                    );
                }
                makeup_restored = true;
            }
        }
        let mut out = cache.base.rgba.clone();
        const CHUNK_PX: usize = 8192;
        out.par_chunks_mut(CHUNK_PX * 4)
            .zip(rgb.par_chunks(CHUNK_PX * 3))
            .for_each(|(out_chunk, src_chunk)| {
                for (pixel, src) in out_chunk.chunks_exact_mut(4).zip(src_chunk.chunks_exact(3)) {
                    pixel[0] = (src[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    pixel[1] = (src[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    pixel[2] = (src[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            });
        out
    } else {
        compose_sized_with_view(
            &cache.base.rgba,
            cache.base.width as usize,
            &mut cache.stages,
            &mut cache.skin_masks,
            cache.features.as_ref(),
            strengths,
            sub,
            view,
            strict_upstream,
        )?
    };
    if composed.len() <= L2_COMPOSED_CACHE_MAX_BYTES {
        cache.composed_l2 = Some((strengths, sub_key, keep_tex_q, composed.clone()));
    } else {
        cache.composed_l2 = None;
    }
    Ok(composed)
}

fn pixels_resident_bytes(px: &Pixels) -> u64 {
    match px {
        Pixels::Memory(v) => (v.len() * std::mem::size_of::<f32>()) as u64,
        Pixels::Disk { .. } => 0,
    }
}

fn stage_resident_bytes(st: &Stage) -> u64 {
    match &st.data {
        StageData::Full(px) => pixels_resident_bytes(px),
        StageData::Sparse(patches) => patches
            .iter()
            .map(|p| {
                (p.delta.len() * 4
                    + p.body_mask.as_ref().map_or(0, |v| v.len() * 4)
                    + p.wocan_mask.as_ref().map_or(0, |v| v.len() * 4)
                    + p.multihead_masks.as_ref().map_or(0, |v| v.len() * 4)
                    + p.high_freq_rgb.as_ref().map_or(0, |v| v.len() * 4)) as u64
            })
            .sum(),
        StageData::Gpu512(batch) => batch
            .deltas
            .iter()
            .map(|d| {
                (d.delta_512.len() * 4
                    + d.mask_512.len() * 4
                    + d.wocan_512.as_ref().map_or(0, |v| v.len() * 4)
                    + d.multihead_masks_512.as_ref().map_or(0, |v| v.len() * 4)
                    + d.high_freq_512.as_ref().map_or(0, |v| v.len() * 4)) as u64
            })
            .sum(),
    }
}

impl Cache {
    pub(super) fn estimated_bytes(&self) -> u64 {
        let mut sum = self.base.rgba.len() as u64
            + self.composed_l2.as_ref().map_or(0, |(_, _, _, v)| v.len() as u64)
            + self.base_rgb_f32.as_ref().map_or(0, |v| (v.len() * 4) as u64);
        for sm in &self.skin_masks {
            if let Some(p) = sm {
                sum = sum.saturating_add(pixels_resident_bytes(p));
            }
        }
        for st in &self.stages {
            if let Some(s) = st {
                sum = sum.saturating_add(stage_resident_bytes(s));
            }
        }
        sum
    }
}

fn estimate_stashed_entry_bytes(entry: &StashedPhotoRetouch) -> u64 {
    let preview = entry.preview_cache.as_ref().map_or(0, Cache::estimated_bytes);
    let draft = entry.draft_cache.as_ref().map_or(0, |d| {
        (d.base_rgba.len() + d.l2_rgba.len()) as u64
    });
    preview.saturating_add(draft)
}

#[cfg(test)]
mod rebuild_tests {
    use super::*;

    #[test]
    fn hand_veins_and_downstream_proven_noop_move_into_viewport_never_crash_strict_upstream() {
        let (w, h) = (64u32, 64u32);
        let mut rt = RetouchRuntime::default();
        let view = View::Region {
            x: 0,
            y: 0,
            width: 32,
            height: 32,
        };
        let req_initial = pm_render_contract::ViewportRect::new(0, 0, 32, 32);
        let mut strengths = [0.0f32; COUNT];
        strengths[StageId::BodyBlemish.index()] = 30.0;
        strengths[StageId::HandVeins.index()] = 75.0;
        strengths[StageId::BodyNeutralGray.index()] = 40.0;
        let sub = SparseSubParams::default();

        let up_hv = feature_upstream_for_view_mode(
            &strengths,
            0.0,
            StageId::HandVeins.index(),
            view,
            true,
        );
        let up_bng = feature_upstream_for_view_mode(
            &strengths,
            0.0,
            StageId::BodyNeutralGray.index(),
            view,
            true,
        );
        let up_bb = feature_upstream_for_view_mode(
            &strengths,
            0.0,
            StageId::BodyBlemish.index(),
            view,
            true,
        );

        let mut stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
        stages[StageId::BodyBlemish.index()] = Some(Stage::new(
            up_bb.clone(),
            StageData::Sparse(vec![]),
        ));
        stages[StageId::HandVeins.index()] = Some(Stage::new(
            up_hv.clone(),
            StageData::Sparse(vec![]),
        ));
        stages[StageId::BodyNeutralGray.index()] = Some(Stage::new(
            up_bng.clone(),
            StageData::Sparse(vec![]),
        ));
        let ckey = String::from("region:initial");
        let geom_key = String::from("g0");
        rt.region_caches.push(Cache {
            key: ckey.clone(),
            geom_key: geom_key.clone(),
            mask_key: "m0".into(),
            non_face_l1_key: "nf0".into(),
            origin: [0, 0],
            base: Frame {
                width: w,
                height: h,
                rgba: vec![128; (w * h * 4) as usize],
                gpu_ms: 0.0,
                mip: 0,
            },
            stages,
            features: None,
            skin_masks: [None, None],
            composed_l2: None,
            base_rgb_f32: None,
            roi_inputs: HashMap::new(),
            roi_masks: HashMap::new(),
        });

        let scope = proven_noop_scope_digest(
            req_initial,
            0,
            &up_hv,
            &geom_key,
            StageId::HandVeins.index(),
        );
        rt.set_coverage(
            &ckey,
            StageId::HandVeins.index(),
            Some(pm_render_contract::StageCoverage::ProvenNoOp {
                valid_rect: req_initial,
                scope_digest: scope,
            }),
        );

        assert!(rt.stage_coverage_valid(
            rt.region_caches.last().unwrap(),
            StageId::HandVeins.index(),
            pm_render_contract::ViewportRect::new(4, 4, 24, 24),
            0,
            &up_hv
        ));
        let composed_init = ensure_composed_l2(
            rt.region_caches.last_mut().unwrap(),
            strengths,
            sub,
            0.0,
            view,
            true,
        )
        .unwrap();
        assert_eq!(composed_init.len(), (w * h * 4) as usize);

        let moved_req = pm_render_contract::ViewportRect::new(16, 16, 48, 48);
        assert!(!rt.stage_coverage_valid(
            rt.region_caches.last().unwrap(),
            StageId::HandVeins.index(),
            moved_req,
            0,
            &up_hv
        ));

        strengths[StageId::BodyBlemish.index()] = 60.0;
        rt.invalidate_stage_and_downstream(view, StageId::BodyBlemish.index());
        let cache_after_inv = rt.region_caches.last().unwrap();
        assert!(cache_after_inv.stages[StageId::HandVeins.index()].is_none());
        assert!(cache_after_inv.stages[StageId::BodyNeutralGray.index()].is_none());
        assert!(cache_after_inv.composed_l2.is_none());

        let new_up_bb =
            feature_upstream_for_view_mode(&strengths, 0.0, StageId::BodyBlemish.index(), view, true);
        let new_up_hv =
            feature_upstream_for_view_mode(&strengths, 0.0, StageId::HandVeins.index(), view, true);
        let new_up_bng = feature_upstream_for_view_mode(
            &strengths,
            0.0,
            StageId::BodyNeutralGray.index(),
            view,
            true,
        );
        {
            let c = rt.region_caches.last_mut().unwrap();
            c.stages[StageId::BodyBlemish.index()] = Some(Stage::new(
                new_up_bb,
                StageData::Sparse(vec![]),
            ));
            c.stages[StageId::HandVeins.index()] = Some(Stage::new(
                new_up_hv,
                StageData::Sparse(vec![SparseDeltaPatch {
                    rect: [32, 32, 36, 36],
                    delta: vec![0.1; 4 * 4 * 3],
                    body_mask: Some(vec![1.0; 4 * 4]),
                    wocan_mask: None,
                    multihead_masks: None,
                    high_freq_rgb: None,
                }]),
            ));
            c.stages[StageId::BodyNeutralGray.index()] = Some(Stage::new(
                new_up_bng,
                StageData::Sparse(vec![]),
            ));
        }
        let composed_moved = ensure_composed_l2(
            rt.region_caches.last_mut().unwrap(),
            strengths,
            sub,
            0.0,
            view,
            true,
        )
        .expect("strict_upstream compose must never fail after HandVeins moves into viewport");
        let hand_px = (33 * w as usize + 33) * 4;
        assert!(
            composed_moved[hand_px] > 128,
            "hand pixel must reflect HandVeins retouch once moved into viewport, got {}",
            composed_moved[hand_px]
        );
    }

    #[test]
    fn eye_size_warp_decoupling_and_multihead_disjoint_batches() {
        let base = AdjustParams::default();
        let eye_only = AdjustParams {
            eye_size: 42.0,
            eye_width: 15.0,
            eye_tilt: -10.0,
            ..AdjustParams::default()
        };
        let delta = warp_delta_mask(&base, &eye_only);
        assert_eq!(delta, WarpZoneMask::EYE);

        assert!(stage_warp_footprint(StageId::EyeHxs.index()).intersects(delta));
        assert!(stage_warp_footprint(StageId::EyeWhiten.index()).intersects(delta));
        assert!(stage_warp_footprint(StageId::EyelidGen.index()).intersects(delta));
        for unchanged in [
            StageId::Blemish,
            StageId::BlemishMultiHead,
            StageId::Textured,
            StageId::NeutralGray,
            StageId::FaceSkinUnify,
            StageId::Flw,
            StageId::Quzhi,
            StageId::Cw,
            StageId::Mow,
            StageId::Czw,
            StageId::ToothRepair,
            StageId::HairSmooth,
            StageId::HandVeins,
            StageId::BodyBlemish,
        ] {
            assert!(
                !stage_warp_footprint(unchanged.index()).intersects(delta),
                "stage {:?} should stay cached when only eyeSize changes",
                unchanged
            );
        }

        let dir = std::env::temp_dir().join("pm_sdk_multihead_route_only_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("retouch")).unwrap();
        std::fs::write(dir.join("retouch/blemish_multihead.onnx"), b"stub").unwrap();
        let p_multi = AdjustParams {
            retouch_blemish: 55.0,
            retouch_blemish_legacy: 30.0,
            ..AdjustParams::default()
        };
        let degs = degrees_with_dir(&p_multi, Some(&dir));
        assert_eq!(degs[StageId::Blemish.index()], 0.0);
        assert!(degs[StageId::BlemishMultiHead.index()] > 55.0);
        let _ = std::fs::remove_dir_all(&dir);

        let mut active = [false; COUNT];
        active[StageId::BlemishMultiHead.index()] = true;
        active[StageId::NeutralGray.index()] = true;
        active[StageId::HandVeins.index()] = true;
        active[StageId::EyeHxs.index()] = true;
        active[StageId::ToothRepair.index()] = true;
        active[StageId::HairSmooth.index()] = true;
        active[StageId::ClothesDetail.index()] = true;
        let waves = consolidate_disjoint_domain_batches(&active);
        assert_eq!(waves.len(), 2);
        assert_eq!(waves[0].len(), 6);
        assert!(waves[0].contains(&StageId::BlemishMultiHead.index()));
        assert!(waves[0].contains(&StageId::HandVeins.index()));
        assert!(waves[0].contains(&StageId::EyeHxs.index()));
        assert!(waves[0].contains(&StageId::ToothRepair.index()));
        assert!(waves[0].contains(&StageId::HairSmooth.index()));
        assert!(waves[0].contains(&StageId::ClothesDetail.index()));
        assert_eq!(waves[1], vec![StageId::NeutralGray.index()]);
    }
}
