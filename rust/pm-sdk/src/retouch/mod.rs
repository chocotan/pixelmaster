use super::*;
use crate::runtime::{default_vram_strategy, VramBudgetStrategy};
use pm_ai::retouch_endpoint::{RetouchEndpointModel, SourceRgb};
#[cfg(test)]
use pm_ai::retouch_endpoint::RetouchPreset;
use rayon::prelude::*;
use std::io::{Read, Seek, SeekFrom, Write};

mod dsp;
mod features;
mod guards;
mod l3_transfer;
mod makeup_protect;
mod params;
mod refiners;
mod registry;
mod snapshot;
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
use l3_transfer::{
    apply_neutral_gray_keep_texture_with_source, crop_rgba_slice, transfer_l3_after_l2,
    transfer_l3_after_l2_slices,
};
pub(crate) use params::{degrees, degrees_with_dir, enabled_with_dir, l1_params, native_params, without_retouch_model_params};
use params::{
    geometry_cache_key, l1_cache_key, non_face_l1_params, recipe_has_l3_grading, SparseSubParams,
};
pub(crate) use registry::{
    has_active_earlier_dep, is_non_face_feature_stage, is_tiled_stage, stage_domains, DomainMask,
    ExecKind, SkinMaskSlot, StageId, COUNT, EXEC_ORDER, STAGE_SPECS,
};
#[cfg(test)]
pub(crate) use registry::stage_exec_pos;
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

fn feature_dep_bucket(v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else {
        ((v / 10.0).round() * 10.0).clamp(10.0, 100.0)
    }
}

/// Unified upstream dependency signature for ANY stage (Tiled or ROI) derived purely from
/// `EXEC_ORDER` and `DomainMask` intersection.
fn feature_upstream_for_view(
    strengths: &[f32],
    wocan_keep: f32,
    stage: usize,
    view: View,
) -> Vec<f32> {
    let exact = matches!(view, View::Full);
    let dom = stage_domains(stage);
    let mut up = Vec::new();
    for &earlier in &EXEC_ORDER {
        if earlier == stage {
            break;
        }
        if earlier >= strengths.len() || !stage_domains(earlier).intersects(dom) {
            continue;
        }
        let s = strengths[earlier];
        let val = if exact {
            s
        } else if is_tiled_stage(earlier) {
            coarse_upstream_bucket(s)
        } else {
            feature_dep_bucket(s)
        };
        up.push(val);
        if earlier == StageId::Qyd.index() {
            let wk = if s > 0.0 {
                let w = wocan_keep.clamp(0.0, 1.0);
                if exact {
                    (w * 1000.0).round() / 1000.0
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

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FeatureDeltaKey {
    geom_key: String,
    upstream: Vec<i32>,
    stage: usize,
}

fn feature_delta_key(
    geom_key: &str,
    strengths: &[f32; COUNT],
    wocan_keep: f32,
    stage: usize,
) -> FeatureDeltaKey {
    let up = feature_upstream_for_view(strengths, wocan_keep, stage, View::Preview);
    FeatureDeltaKey {
        geom_key: geom_key.to_string(),
        upstream: up.into_iter().map(|v| (v * 100.0).round() as i32).collect(),
        stage,
    }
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

struct StashedPhotoRetouch {
    path: PathBuf,
    stamp: (u64, std::time::SystemTime),
    preview_cache: Option<Cache>,
    draft_cache: Option<DraftL1L2Cache>,
}

pub(crate) struct RetouchRuntime {
    models: [Option<RetouchEndpointModel>; COUNT],
    model_lru: Vec<usize>,
    caches: [Option<Cache>; 4],
    region_caches: Vec<Cache>,
    feature_delta_cache: HashMap<FeatureDeltaKey, Vec<features::CachedFeatureDelta512>>,
    feature_delta_order: std::collections::VecDeque<FeatureDeltaKey>,
    pub(super) draft_l1_l2_cache: Option<DraftL1L2Cache>,
    photo_l2_lru: Vec<StashedPhotoRetouch>,
    vram_strategy: Arc<dyn VramBudgetStrategy>,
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
            models: std::array::from_fn(|_| None),
            model_lru: Vec::new(),
            caches: std::array::from_fn(|_| None),
            region_caches: Vec::new(),
            feature_delta_cache: HashMap::new(),
            feature_delta_order: std::collections::VecDeque::new(),
            draft_l1_l2_cache: None,
            photo_l2_lru: Vec::new(),
            vram_strategy,
            #[cfg(feature = "wgpu-backend")]
            export_accepted: None,
            export_shared_models: [false; COUNT],
        }
    }

    pub(crate) fn set_vram_strategy(&mut self, strategy: Arc<dyn VramBudgetStrategy>) {
        self.vram_strategy = strategy;
        let max_sess = self.vram_strategy.max_resident_retouch_sessions();
        self.trim_resident_sessions(max_sess);
        let lru_cap = self.vram_strategy.photo_l2_lru_capacity();
        while self.photo_l2_lru.len() > lru_cap {
            self.photo_l2_lru.remove(0);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.caches = std::array::from_fn(|_| None);
        self.region_caches.clear();
        self.feature_delta_cache.clear();
        self.feature_delta_order.clear();
        self.draft_l1_l2_cache = None;
        self.photo_l2_lru.clear();
    }

    /// Per-photo L2 host-RAM cache switch: stash the outgoing photo's preview retouch
    /// stages (0 GPU VRAM) and restore the incoming photo's cached stages if previously
    /// edited, avoiding ONNX re-inference on filmstrip back-and-forth.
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
                });
            }
        }
        self.caches = std::array::from_fn(|_| None);
        self.region_caches.clear();
        self.feature_delta_cache.clear();
        self.feature_delta_order.clear();
        self.draft_l1_l2_cache = None;
        if let Some(pos) = self
            .photo_l2_lru
            .iter()
            .position(|e| e.path == next_path && e.stamp == next_stamp)
        {
            let restored = self.photo_l2_lru.remove(pos);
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
        if !self.feature_delta_cache.contains_key(&key) {
            self.feature_delta_order.push_back(key.clone());
        }
        self.feature_delta_cache.insert(key, deltas);
        while self.feature_delta_cache.len() > FEATURE_DELTA_CACHE_LIMIT {
            if let Some(evict) = self.feature_delta_order.pop_front() {
                self.feature_delta_cache.remove(&evict);
            } else {
                break;
            }
        }
    }

    /// Trim resident GPU retouch sessions down to `max_keep` to coordinate VRAM with heavy tools.
    pub(crate) fn trim_resident_sessions(&mut self, max_keep: usize) {
        while self.model_lru.len() > max_keep {
            let Some(pos) = self.model_lru.iter().position(|&i| !self.export_shared_models[i]) else { break; };
            let evict = self.model_lru.remove(pos);
            if let Some(model) = self.models[evict].as_mut() {
                model.unload_session();
            }
        }
    }

    fn touch_model(&mut self, index: usize) {
        if let Some(pos) = self.model_lru.iter().position(|&i| i == index) {
            self.model_lru.remove(pos);
        }
        self.model_lru.push(index);
        let limit = self.vram_strategy.max_resident_retouch_sessions().clamp(1, COUNT);
        while self.model_lru.len() > limit {
            let Some(pos) = self.model_lru.iter().position(|&i| i != index && !self.export_shared_models[i]) else { break; };
            let evict = self.model_lru.remove(pos);
            if evict != index {
                if let Some(model) = self.models[evict].as_mut() {
                    model.unload_session();
                }
            }
        }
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

enum StageData {
    Full(Pixels),
    Sparse(Vec<SparseDeltaPatch>),
}

struct Stage {
    upstream: Vec<f32>,
    data: StageData,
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
    Memory(Vec<f32>),
    Disk { file: fs::File, len: usize },
}

impl Pixels {
    fn new(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(4)
            .context("retouch delta extent overflow")?;
        if bytes <= DELTA_MEMORY_BYTES {
            return Ok(Self::Memory(vec![0.0; len]));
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
            Self::Memory(v) => v[offset..offset + values.len()].copy_from_slice(values),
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
    let sub_key = sub.cache_key();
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
