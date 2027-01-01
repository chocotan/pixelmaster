use super::*;
use crate::runtime::{default_vram_strategy, VramBudgetStrategy};
use pm_ai::retouch_endpoint::{RetouchEndpointModel, SourceRgb};
#[cfg(test)]
use pm_ai::retouch_endpoint::RetouchPreset;
// Retained for child modules (`stages`, `l3_transfer`, `features`, `render`) importing `use super::*;`.
#[allow(unused_imports)]
use rayon::prelude::*;
use std::sync::Mutex;

pub(super) fn next_gpu_tag() -> u64 {
    crate::execution::next_artifact_id().expect("retouch material identity exhausted").0
}

pub(in crate::retouch) fn next_retouch_buffer_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

mod dsp;
pub(crate) mod effect_pyramid;
mod features;
pub(crate) use features::clear_wrinkles323_shared_cache;
mod gpu_compose;
mod guards;
mod keys;
type CompositionKey = [u32; 24];
mod l3_transfer;
pub(crate) mod model_pool;
pub(crate) mod makeup_protect;
mod neutral_gray;
#[cfg(test)]
mod neutral_gray_sdk_tests;
mod params;
mod pixels;
#[cfg(test)]
mod rebuild_tests;
pub(crate) mod refiners;
pub(crate) mod registry;
pub(crate) mod role_routing;
mod request;
mod request_cache;
pub(crate) use request_cache::SparseDeltaPersistence;
mod snapshot;
mod stash;
#[cfg(feature = "local-retouch")]
mod sxb;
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
pub(crate) use features::features_enabled_with_dir;
pub use features::validate_feature_geometry;
#[cfg(test)]
pub(in crate::retouch) use keys::{feature_delta_key, feature_upstream_for_view, stage_upstream};
#[cfg(test)]
pub(super) use keys::feature_upstream_for_view_mode;
pub(in crate::retouch) use keys::feature_upstream_for_view_mode_sub;
pub(super) use keys::proven_noop_scope_digest;
#[cfg(test)]
pub(in crate::retouch) use keys::TiledBlockKey;
pub(in crate::retouch) use keys::{
    compose_sub_key, dependency_bits, feature_delta_key_sub, FeatureDeltaKey,
    StageQuality,
};
#[cfg(test)]
pub(crate) use l3_transfer::apply_neutral_gray_keep_texture;
#[cfg(test)]
use l3_transfer::transfer_l3_after_l2;
use l3_transfer::{crop_rgba_slice, transfer_l3_after_l2_slices};
#[cfg(any(test, feature = "local-retouch", feature = "wgpu-backend"))]
pub(crate) use params::native_params;
pub(crate) use params::{
    enabled_with_dir, l1_params, released_degrees,
    strip_native_retouch_stages, warp_delta_mask, without_retouch_model_params,
};
use params::{
    degrees_with_dir, geometry_cache_key, l1_cache_key, non_face_l1_params, recipe_has_l3_grading,
    same_non_liquify_frame_transform, strip_liquify_params, SparseSubParams,
};
#[cfg(test)]
pub(in crate::retouch) use pixels::ensure_composed_l2;
pub(in crate::retouch) use pixels::{
    ensure_base_rgb_f32, ensure_composed_l2_arc, Gpu512Batch, Stage, StageData,
};
#[cfg(test)]
pub(in crate::retouch) use pixels::Pixels;
pub(super) use pixels::SparseDeltaPatch;
pub(super) use stash::{CachedLiveL3, DraftL1L2Cache, InteractiveWarpBase};
use stash::StashedPhotoRetouch;

pub(crate) fn degrees(p: &AdjustParams) -> [f32; COUNT] {
    degrees_with_dir(p, None)
}

pub(crate) use registry::stage_exec_pos;
#[cfg(test)]
pub(crate) use registry::{consolidate_disjoint_domain_batches, stage_warp_footprint};
pub(crate) use registry::{
    has_active_earlier_dep, stage_domains,
    DomainMask, StageId, WarpZoneMask, COUNT,
    EXEC_ORDER, STAGE_SPECS,
};
#[cfg(test)]
pub(crate) use render::crop_frame;
#[cfg(test)]
pub(crate) use render::fit_frame;
pub(crate) use render::{full_preview, preview_dimensions, render_full_base};
use stages::*;

// These values remain part of the persistent ROI execution-contract digest.
const CORE: u32 = 512;
const HALO: u32 = 160;
// ROI stages operate on the requested region without whole-frame model padding.
const ROI_STAGE_HALO: u32 = 0;
const PREVIEW_EDGE: u32 = 2048;
pub(crate) const REGION_EDGE: u32 = 1536;
const L2_COMPOSED_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
const REGION_CACHE_LIMIT: usize = 16;
const FEATURE_DELTA_CACHE_LIMIT: usize = 64;
#[cfg(test)]
const TILED_BLOCK_CACHE_LIMIT: usize = 64;
const DELTA_MEMORY_BYTES: usize = 256 * 1024 * 1024;

#[cfg(test)]
const PRESETS: [RetouchPreset; COUNT] = {
    let mut out = [RetouchPreset::FaceBlemish; COUNT];
    let mut i = 0;
    while i < COUNT {
        out[i] = STAGE_SPECS[i].preset;
        i += 1;
    }
    out
};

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

pub(crate) struct RetouchRuntime {
    models: [Arc<Mutex<Option<RetouchEndpointModel>>>; COUNT],
    model_lru: Vec<usize>,
    caches: Box<[Option<Cache>; 4]>,
    region_caches: Vec<Cache>,
    feature_delta_cache: HashMap<FeatureDeltaKey, Arc<Vec<features::CachedFeatureDelta512>>>,
    partial_feature_deltas: HashMap<FeatureDeltaKey, Vec<features::CachedFeatureDelta512>>,
    feature_delta_order: std::collections::VecDeque<FeatureDeltaKey>,
    pub(super) raw_wrinkles_512: HashMap<u64, Vec<f32>>,
    #[cfg(test)]
    pub(super) tiled_block_cache: HashMap<TiledBlockKey, Arc<Vec<f32>>>,
    #[cfg(test)]
    pub(super) tiled_block_order: std::collections::VecDeque<TiledBlockKey>,
    pub(super) draft_l1_l2_cache: Option<DraftL1L2Cache>,
    pub(super) cached_live_l3: Option<CachedLiveL3>,
    pub(super) cached_display_source: Option<CachedLiveL3>,
    pub(super) last_interactive_l2_sig: Option<(String, [f32; COUNT], CompositionKey, u32)>,
    pub(super) interactive_warp_base: Option<InteractiveWarpBase>,
    // At most one exact canonical pair per active photo. Never an export or model input.
    zoom_material: Option<Arc<render::ZoomMaterial>>,
    stage_coverages: HashMap<String, [Option<pm_render_contract::StageCoverage>; COUNT]>,
    l1_snapshots: HashMap<String, AdjustParams>,
    makeup_protect_masks: gpu_compose::ProtectionCache,
    // Keep the public registration alive until replacement or runtime drop.
    // The current compositor does not dispatch through this optional bridge.
    _gpu_bridge: Option<Arc<dyn GpuDeltaAtlasBridge>>,
    photo_l2_lru: Vec<StashedPhotoRetouch>,
    vram_strategy: Arc<dyn VramBudgetStrategy>,
    last_model_digests: [Option<([u8; 32], Option<[u8; 32]>)>; COUNT],
    pub(super) model_generation: u64,
    #[cfg(feature = "wgpu-backend")]
    export_accepted: Option<Box<RetouchRuntime>>,
    export_shared_models: [bool; COUNT],
}

macro_rules! init_retouch_runtime {
    ($vram_strategy:expr) => {
        RetouchRuntime {
            models: std::array::from_fn(|_| Arc::new(Mutex::new(None))),
            model_lru: Vec::new(),
            caches: vec![None, None, None, None].into_boxed_slice().try_into().ok().unwrap(),
            region_caches: Vec::new(),
            feature_delta_cache: HashMap::new(),
            partial_feature_deltas: HashMap::new(),
            feature_delta_order: std::collections::VecDeque::new(),
            raw_wrinkles_512: HashMap::new(),
            #[cfg(test)]
            tiled_block_cache: HashMap::new(),
            #[cfg(test)]
            tiled_block_order: std::collections::VecDeque::new(),
            draft_l1_l2_cache: None,
            cached_live_l3: None,
            cached_display_source: None,
            last_interactive_l2_sig: None,
            interactive_warp_base: None,
            zoom_material: None,
            stage_coverages: HashMap::new(),
            l1_snapshots: HashMap::new(),
            makeup_protect_masks: HashMap::new(),
            _gpu_bridge: None,
            photo_l2_lru: Vec::new(),
            vram_strategy: $vram_strategy,
            last_model_digests: [None; COUNT],
            model_generation: 0,
            #[cfg(feature = "wgpu-backend")]
            export_accepted: None,
            export_shared_models: [false; COUNT],
        }
    };
}

impl Default for RetouchRuntime {
    fn default() -> Self {
        init_retouch_runtime!(default_vram_strategy())
    }
}

impl RetouchRuntime {
    #[cfg(feature = "wgpu-backend")]
    pub(crate) fn with_strategy(vram_strategy: Arc<dyn VramBudgetStrategy>) -> Self {
        init_retouch_runtime!(vram_strategy)
    }

    pub(crate) fn set_gpu_bridge(&mut self, bridge: Option<Arc<dyn GpuDeltaAtlasBridge>>) {
        self._gpu_bridge = bridge;
    }

    fn coverage_for(&self, cache_key: &str, stage: usize) -> Option<pm_render_contract::StageCoverage> {
        self.stage_coverages.get(cache_key).and_then(|arr| arr.get(stage).copied().flatten())
    }

    fn set_coverage(&mut self, cache_key: &str, stage: usize, cov: Option<pm_render_contract::StageCoverage>) {
        if stage >= COUNT { return; }
        let arr = self.stage_coverages.entry(cache_key.to_string()).or_insert_with(|| std::array::from_fn(|_| None));
        arr[stage] = cov;
    }

    fn clear_cache_metadata(&mut self, cache_key: &str) {
        // Preview, comparison and a full-size region can share a material
        // identity. Never remove the last proof of coverage from a live view.
        if self.caches.iter().flatten().chain(&self.region_caches).any(|c| c.key == cache_key) {
            return;
        }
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
            Some(pm_render_contract::StageCoverage::ProvenNoOp { valid_rect, scope_digest }) => {
                valid_rect.contains_rect(req_rect)
                    && scope_digest == proven_noop_scope_digest(valid_rect, halo, expected_up, &cache.geom_key, stage)
            }
            None => true,
        }
    }

    /// Keep per-stage pixels and their coverage in lockstep on invalidation.
    fn invalidate_stage_and_downstream(&mut self, view: View, stage: usize) {
        let Some(id) = StageId::from_index(stage) else { return };
        let cache = match view {
            View::Region { .. } => self.region_caches.last_mut(),
            _ => self.caches[view.slot()].as_mut(),
        };
        if let Some(cache) = cache {
            let coverage = self.stage_coverages.get_mut(&cache.key);
            cache.discard_materials(registry::affected_stages(id), coverage);
        }
    }

    #[cfg(all(test, feature = "wgpu-backend"))]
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
            base_id: next_retouch_buffer_id(),
            base: Frame { width: w, height: h, rgba: vec![128; (w as usize) * (h as usize) * 4], gpu_ms: 0.0, mip: 0 },
            stages: std::array::from_fn(|_| None),
            features: None,
            skin_masks: [None, None],
            composed_l2_id: 0,
            composed_l2: None,
            composed_l2_prefix: None,
            base_rgb_f32: None,
            roi_inputs: HashMap::new(),
            native_hd_roi_inputs: HashMap::new(),
            roi_masks: HashMap::new(),
        });
    }

    fn cache(&self, view: View) -> Option<&Cache> {
        match view {
            View::Region { .. } => self.region_caches.last(),
            _ => self.caches[view.slot()].as_ref(),
        }
    }

    fn cache_mut(&mut self, view: View) -> Option<&mut Cache> {
        match view {
            View::Region { .. } => self.region_caches.last_mut(),
            _ => self.caches[view.slot()].as_mut(),
        }
    }
}

impl Cache {
    /// Deleting a material must also discard its proof of coverage, including
    /// the special case where an empty ROI was valid only in the old viewport.
    fn discard_materials(
        &mut self,
        affected: impl Iterator<Item = usize>,
        mut coverage: Option<&mut [Option<pm_render_contract::StageCoverage>; COUNT]>,
    ) {
        self.composed_l2 = None;
        self.composed_l2_prefix = None;
        for i in affected {
            self.stages[i] = None;
            if let Some(entries) = &mut coverage {
                entries[i] = None;
            }
        }
    }
}

struct Cache {
    key: String,
    geom_key: String,
    mask_key: String,
    non_face_l1_key: String,
    origin: [u32; 2],
    base_id: u64,
    base: Frame,
    stages: [Option<Stage>; COUNT],
    features: Option<features::Context>,
    #[cfg(test)]
    skin_masks: [Option<Pixels>; 2],
    composed_l2_id: u64,
    composed_l2: Option<Box<([f32; COUNT], CompositionKey, u32, Arc<[u8]>)>>,
    composed_l2_prefix: Option<Box<([f32; COUNT], CompositionKey, usize, Vec<f32>)>>,
    /// Materialized `base` flat RGB f32 buffer for fast zero-dep ROI cropping & unified cascade.
    base_rgb_f32: Option<Vec<f32>>,
    /// Shared resized ROI RGB inputs `(rect, edge) -> SourceRgb` for zero-dependency stages.
    roi_inputs: HashMap<([u32; 4], usize), Arc<SourceRgb>>,
    /// Native full-resolution L1 RGB crops `(rect, edge) -> SourceRgb` for super-resolved face ROIs.
    native_hd_roi_inputs: HashMap<([u32; 4], usize), Arc<SourceRgb>>,
    /// Shared ROI semantic masks + pixel gates (geometry/mask invariant within this Cache).
    roi_masks: HashMap<features::RoiMaskKey, Arc<features::CachedRoiMask>>,
}
