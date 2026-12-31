//! Multi-photo L2 stash, bounded LRU caches, model session residency, and byte-level memory accounting.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::runtime::VramBudgetStrategy;
use crate::session_state::{SourceVersion, StashedAnalysis};
use crate::{AdjustParams, Frame};

use super::features;
use super::keys::{FeatureDeltaKey, RamTiledStageKey, TiledBlockKey};
use super::registry::{self, stage_domains, COUNT, EXEC_ORDER};
use super::{
    Cache, RetouchRuntime, View, FEATURE_DELTA_CACHE_LIMIT, RAM_TILED_STAGE_MAX_BYTES,
    TILED_BLOCK_CACHE_LIMIT,
};

pub(crate) struct DraftL1L2Cache {
    pub(crate) key: String,
    pub(crate) strengths: [f32; COUNT],
    pub(crate) sub_key: [u32; 24],
    pub(crate) keep_tex_q: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) base_id: u64,
    pub(crate) l2_id: u64,
    pub(crate) base_rgba: Arc<[u8]>,
    pub(crate) l2_rgba: Arc<[u8]>,
}

pub(crate) struct CachedLiveL3 {
    pub(crate) key: String,
    pub(crate) frame: Arc<Frame>,
}

pub(crate) struct InteractiveWarpBase {
    pub(crate) mask_key: String,
    pub(crate) non_warp_l3_sig: u64,
    pub(crate) strengths: [f32; COUNT],
    pub(crate) sub_key: [u32; 24],
    pub(crate) keep_tex_q: u32,
    pub(crate) model_generation: u64,
    pub(crate) model_stamps_sig: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) base_params: Box<AdjustParams>,
    pub(crate) rgba: Arc<Vec<u8>>,
}

pub(super) struct StashedPhotoRetouch {
    pub(super) path: PathBuf,
    pub(super) version: SourceVersion,
    analysis: Option<StashedAnalysis>,
    pub(super) model_generation: u64,
    pub(super) active_model_digests: [Option<([u8; 32], Option<[u8; 32]>)>; COUNT],
    pub(super) preview_cache: Option<Cache>,
    pub(super) draft_cache: Option<DraftL1L2Cache>,
    pub(super) preview_coverage: Option<[Option<pm_render_contract::StageCoverage>; COUNT]>,
    pub(super) preview_l1: Option<AdjustParams>,
}

impl RetouchRuntime {
    /// Invalidate cached outputs for one stage (and its downstream domain dependents) when its
    /// on-disk ONNX model digest changes, without evicting unrelated stages or L1/mask caches.
    pub(crate) fn invalidate_model_changed(&mut self, stage: usize) {
        self.model_generation = self.model_generation.wrapping_add(1);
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
            c.composed_l2_prefix = None;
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
        self.photo_l2_lru
            .retain(|e| e.model_generation == self.model_generation);
        self.zoom_material = None;
        self.draft_l1_l2_cache = None;
        self.cached_live_l3 = None;
        self.cached_display_source = None;
        self.last_interactive_l2_sig = None;
        self.interactive_warp_base = None;
    }

    pub(crate) fn set_vram_strategy(&mut self, strategy: Arc<dyn VramBudgetStrategy>) {
        self.vram_strategy = strategy;
        let max_sess = self.vram_strategy.max_resident_retouch_sessions();
        self.trim_resident_sessions(max_sess);
        self.enforce_resident_limit(
            true,
            self.vram_strategy.max_resident_cpu_retouch_sessions(),
            None,
        );
        let lru_cap = self.vram_strategy.photo_l2_lru_capacity();
        while self.photo_l2_lru.len() > lru_cap {
            self.photo_l2_lru.remove(0);
        }
    }

    /// Invalidate only the currently open photo's L2 caches (e.g. when its AI analysis or DCP
    /// changes), preserving stashed L2 entries for other photos and loaded model sessions (`P1-5`).
    pub(crate) fn invalidate_active_photo_preserving_l2(&mut self) {
        self.zoom_material = None;
        self.partial_feature_deltas.clear();
        self.raw_wrinkles_512.clear();
        for slot in self.caches.iter_mut() {
            *slot = None;
        }
        self.region_caches.clear();
        self.feature_delta_cache.clear();
        self.feature_delta_order.clear();
        self.tiled_block_cache.clear();
        self.tiled_block_order.clear();
        self.ram_tiled_stage_cache.clear();
        self.ram_tiled_stage_order.clear();
        self.ram_tiled_stage_bytes = 0;
        self.draft_l1_l2_cache = None;
        self.cached_live_l3 = None;
        self.cached_display_source = None;
        self.last_interactive_l2_sig = None;
        self.interactive_warp_base = None;
        self.stage_coverages.clear();
        self.l1_snapshots.clear();
        self.makeup_protect_masks.clear();
    }

    #[cfg(test)]
    pub(crate) fn clear(&mut self) {
        self.invalidate_active_photo_preserving_l2();
        self.photo_l2_lru.clear();
    }

    #[cfg(test)]
    pub(crate) fn has_stashed_photo(&self, path: &Path) -> bool {
        self.photo_l2_lru.iter().any(|e| e.path == path)
    }

    /// Stash the outgoing photo's preview L2 cache into `photo_l2_lru` bounded by `max_stash_bytes`
    /// (`min(1 GiB, R / 32)`) and count capacity, without discarding other photos (`P1-5`).
    pub(crate) fn stash_outgoing_photo(
        &mut self,
        prev: Option<(PathBuf, SourceVersion)>,
        analysis: Option<StashedAnalysis>,
        max_stash_bytes: u64,
    ) {
        let lru_cap = self.vram_strategy.photo_l2_lru_capacity();
        if let Some((prev_path, version)) = prev {
            let prev_preview = self.caches[View::Preview.slot()].take();
            let prev_draft = self.draft_l1_l2_cache.take();
            let prev_cov = prev_preview
                .as_ref()
                .and_then(|c| self.stage_coverages.remove(&c.key));
            let prev_l1 = prev_preview
                .as_ref()
                .and_then(|c| self.l1_snapshots.remove(&c.key));
            if (analysis.is_some() || prev_preview.is_some()) && lru_cap > 0 && max_stash_bytes > 0 {
                self.photo_l2_lru.retain(|e| e.path != prev_path);
                let mut entry = StashedPhotoRetouch {
                    path: prev_path,
                    version,
                    analysis,
                    model_generation: self.model_generation,
                    active_model_digests: self.last_model_digests,
                    preview_cache: prev_preview,
                    draft_cache: prev_draft,
                    preview_coverage: prev_cov,
                    preview_l1: prev_l1,
                };
                // An oversized photo must not evict every other photo. Keep its L2 alone if it fits.
                if estimate_stashed_entry_bytes(&entry) > max_stash_bytes {
                    entry.analysis = None;
                }
                if (entry.analysis.is_some() || entry.preview_cache.is_some())
                    && estimate_stashed_entry_bytes(&entry) <= max_stash_bytes
                {
                    self.photo_l2_lru.push(entry);
                    self.enforce_stash_budget(lru_cap, max_stash_bytes);
                }
            }
        }
        self.invalidate_active_photo_preserving_l2();
    }

    pub(crate) fn take_stashed_analysis(&mut self, path: &Path, version: SourceVersion) -> Option<StashedAnalysis> {
        let index = self.photo_l2_lru.iter().position(|e| e.path == path && e.version == version)?;
        let entry = &mut self.photo_l2_lru[index];
        let analysis = entry.analysis.take();
        if entry.preview_cache.is_none() {
            self.photo_l2_lru.remove(index);
        }
        analysis
    }

    /// Restore a matching stashed preview L2 cache after `analysis`, `dcp`, and `masks` are ready.
    pub(crate) fn restore_stashed_photo(&mut self, next_path: &Path, version: SourceVersion) {
        if let Some(pos) = self.photo_l2_lru.iter().position(|e| {
            e.path == next_path
                && e.version == version
                && e.model_generation == self.model_generation
                && stashed_model_digests_compatible(
                    &e.active_model_digests,
                    &self.last_model_digests,
                )
        }) {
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

    pub(super) fn insert_feature_delta(
        &mut self,
        key: FeatureDeltaKey,
        deltas: Vec<features::CachedFeatureDelta512>,
    ) {
        if let Some(pos) = self.feature_delta_order.iter().position(|k| k == &key) {
            self.feature_delta_order.remove(pos);
        }
        self.feature_delta_order.push_back(key.clone());
        self.feature_delta_cache.insert(key, Arc::new(deltas));
        while self.feature_delta_cache.len() > FEATURE_DELTA_CACHE_LIMIT {
            if let Some(evict) = self.feature_delta_order.pop_front() {
                self.feature_delta_cache.remove(&evict);
            } else {
                break;
            }
        }
    }

    pub(super) fn retain_partial_features(
        &mut self,
        key: FeatureDeltaKey,
        deltas: Vec<features::CachedFeatureDelta512>,
    ) {
        if deltas.is_empty() {
            return;
        }
        self.partial_feature_deltas.insert(key, deltas);
        while self.partial_feature_deltas.len() > FEATURE_DELTA_CACHE_LIMIT {
            let key = self.partial_feature_deltas.keys().next().unwrap().clone();
            self.partial_feature_deltas.remove(&key);
        }
    }

    pub(super) fn find_interactive_feature_delta(
        &self,
        geom_key: &str,
        stage: usize,
    ) -> Option<(FeatureDeltaKey, Vec<features::CachedFeatureDelta512>)> {
        self.feature_delta_order
            .iter()
            .rev()
            .find(|k| k.stage == stage && k.geom_key == geom_key)
            .and_then(|k| {
                self.feature_delta_cache
                    .get(k)
                    .map(|deltas| (k.clone(), deltas.as_ref().clone()))
            })
    }

    pub(crate) fn insert_tiled_block(&mut self, key: TiledBlockKey, block: Arc<Vec<f32>>) {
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

    pub(crate) fn get_ram_tiled_stage(&mut self, key: &RamTiledStageKey) -> Option<Arc<Vec<f32>>> {
        let hit = self.ram_tiled_stage_cache.get(key).cloned()?;
        if let Some(pos) = self.ram_tiled_stage_order.iter().position(|k| k == key) {
            self.ram_tiled_stage_order.remove(pos);
            self.ram_tiled_stage_order.push_back(key.clone());
        }
        Some(hit)
    }

    pub(crate) fn insert_ram_tiled_stage(&mut self, key: RamTiledStageKey, data: Arc<Vec<f32>>) {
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
    fn model_residency(&self, index: usize) -> Option<bool> {
        let slot = self.models[index].try_lock().ok()?;
        let model = slot.as_ref().filter(|model| model.session_loaded())?;
        Some(model.execution_provider() == Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu))
    }

    fn enforce_resident_limit(&mut self, cpu: bool, limit: usize, protected: Option<usize>) {
        loop {
            let count = self.model_lru.iter().filter(|&&i| self.model_residency(i) == Some(cpu)).count();
            if count <= limit { break; }
            let Some(position) = self.model_lru.iter().position(|&i| {
                Some(i) != protected && !self.export_shared_models[i] && self.model_residency(i) == Some(cpu)
            }) else { break; };
            let index = self.model_lru[position];
            let slot = self.models[index].clone();
            let Ok(mut model) = slot.try_lock() else { break; };
            if let Some(model) = model.as_mut() { model.unload_session(); }
            self.model_lru.remove(position);
        }
    }

    /// Heavy GPU tools trim GPU sessions only; host sessions keep their independent budget.
    pub(crate) fn trim_resident_sessions(&mut self, max_keep: usize) {
        self.enforce_resident_limit(false, max_keep, None);
    }

    /// Reclaim excess GPU retouch sessions when switching photos on the filmstrip.
    pub(crate) fn trim_on_photo_switch(&mut self) {
        let keep = self.vram_strategy.trim_on_photo_switch_keep();
        self.trim_resident_sessions(keep);
    }

    /// Clear cached zoom material on idle/minimize trim.
    pub(crate) fn clear_zoom_material(&mut self) {
        self.zoom_material = None;
    }

    pub(super) fn touch_model(&mut self, index: usize) {
        if let Some(pos) = self.model_lru.iter().position(|&i| i == index) {
            self.model_lru.remove(pos);
        }
        self.model_lru.push(index);
        self.enforce_resident_limit(
            true,
            self.vram_strategy.max_resident_cpu_retouch_sessions().clamp(1, COUNT),
            Some(index),
        );
        self.enforce_resident_limit(
            false,
            self.vram_strategy.max_resident_retouch_sessions().clamp(1, COUNT),
            Some(index),
        );
    }
}

fn stashed_model_digests_compatible(
    stashed: &[Option<([u8; 32], Option<[u8; 32]>)>; COUNT],
    current: &[Option<([u8; 32], Option<[u8; 32]>)>; COUNT],
) -> bool {
    stashed
        .iter()
        .zip(current.iter())
        .all(|(old, cur)| match (old, cur) {
            (Some(a), Some(b)) => a == b,
            (Some(_), None) => false,
            (None, _) => true,
        })
}

fn estimate_stashed_entry_bytes(entry: &StashedPhotoRetouch) -> u64 {
    let preview = entry.preview_cache.as_ref().map_or(0, Cache::estimated_bytes);
    let draft = entry
        .draft_cache
        .as_ref()
        .map_or(0, |d| (d.base_rgba.len() + d.l2_rgba.len()) as u64);
    let analysis = entry.analysis.as_ref().map_or(0, |(_, a)| crate::execution::analysis_resident_bytes(a));
    preview.saturating_add(draft).saturating_add(analysis)
}
