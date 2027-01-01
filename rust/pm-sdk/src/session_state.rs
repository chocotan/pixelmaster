//! Cohesive internal state aggregates extracted from `Session` (Phase R3.1).
//!
//! Splitting `Session`'s 23 flat fields into three lifecycle-aligned structs ensures
//! photo switches and `Session::close()` reset all dependent state atomically without
//! missing individual cache or dirty-tracking fields.

use crate::{ai_remove, liquify, repair};
use anyhow::{Context, Result};
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::dcp::{DcpProfile, RawColorMeta};
use std::{collections::HashMap, path::PathBuf, sync::Arc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct SourceVersion {
    pub stamp: (u64, std::time::SystemTime),
    pub sha256: [u8; 32],
}

#[derive(Default)]
pub(crate) struct AnalysisRevision {
    pub current: std::sync::atomic::AtomicU64,
    pub issued: std::sync::atomic::AtomicU64,
    pub persisted: std::sync::Mutex<std::collections::HashSet<[u8; 32]>>,
}

pub struct AnalysisRevisions {
    pub(crate) root: Option<PathBuf>,
    pub(crate) active: HashMap<[u8; 32], u64>,
}

pub(crate) type StashedAnalysis = (crate::execution::ArtifactKey, Arc<PhotoAnalysis>);

#[derive(Clone)]
pub(crate) struct AnalysisVersion {
    pub shared_key: Option<crate::execution::ArtifactKey>,
    pub revision: Arc<AnalysisRevision>,
    pub generation: u64,
    pub pinned: bool,
    pub refresh: bool,
    pub runtime: [u8; 32],
    pub device: String,
    pub device_generation: u64,
    pub catalog: [u8; 32],
    pub models: PathBuf,
    pub ort_library: Option<PathBuf>,
    pub usable_masks: bool,
    pub transient: bool,
    pub legacy: bool,
}

/// Currently opened photograph, decoded pixel buffer, RAW metadata, and AI analysis.
#[derive(Default)]
pub(crate) struct LoadedDocument {
    pub path: Option<PathBuf>,
    pub decoded: Option<Arc<pm_engine::DecodedImage>>,
    pub source_stamp: Option<(u64, std::time::SystemTime)>,
    pub source_sha256: Option<[u8; 32]>,
    pub custom_masks_digest: std::sync::Mutex<[u8; 32]>,
    pub custom_masks_need_analysis: std::sync::atomic::AtomicBool,
    pub local_ai: std::sync::Mutex<crate::masks::ai_local::LocalAiMaskState>,
    pub remove_ops_digest: [u8; 32],
    pub has_unkeyed_auxiliary_state: bool,
    pub dcp_content_sha256: Option<[u8; 32]>,
    pub raw_color_meta: Option<RawColorMeta>,
    pub analysis: Option<Arc<PhotoAnalysis>>,
    pub reopening_analysis: Option<StashedAnalysis>,
    pub gingiva: crate::session::gingiva::GingivaState,
    pub analysis_scope: Option<pm_ai::analyzer::AnalysisScope>,
    pub analysis_payload_key: Option<String>,
    pub analysis_contract: Option<crate::execution::InstalledAnalysisContract>,
    pub analysis_version: Option<AnalysisVersion>,
    pub analysis_install_id: u64,
    pub open_analysis_install_id: Option<u64>,
    pub analysis_from_cache: bool,
    pub hair: crate::overlays::HairState,
    pub export_generation: Option<u64>,
    pub last_crop: Option<pm_engine::crop::CropSettings>,
    /// Cached monocular relative depth map for active source (`source_sha256`, `DepthMap`).
    pub depth_map: std::sync::Arc<std::sync::Mutex<Option<([u8; 32], Arc<pm_ai::depth::DepthMap>)>>>,
    /// Monotonic generation bumped on `LoadedDocument::clear()` so stale async depth threads cannot overwrite newer photos.
    pub depth_generation: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// Capacity-bounded LRU cache for decoded photos so switching back and forth between
/// recent photos skips LibRaw demosaic (~1.2s) while bounding resident RAM.
pub(crate) struct DecodedLruCache {
    entries: Vec<(
        PathBuf,
        SourceVersion,
        Arc<pm_engine::DecodedImage>,
        Option<RawColorMeta>,
    )>,
    capacity: usize,
    byte_limit: u64,
}

impl DecodedLruCache {
    pub fn new(byte_limit: u64) -> Self {
        Self { entries: Vec::new(), capacity: 4, byte_limit }
    }

    #[cfg(test)]
    fn with_capacity(capacity: usize) -> Self {
        Self { capacity, ..Self::new(u64::MAX) }
    }

    pub fn get_by_stamp(
        &mut self,
        path: &std::path::Path,
        stamp: (u64, std::time::SystemTime),
    ) -> Option<(SourceVersion, Arc<pm_engine::DecodedImage>, Option<RawColorMeta>)> {
        self.get_matching(path, |v| v.stamp == stamp)
    }

    fn get_matching(
        &mut self,
        path: &std::path::Path,
        matches_version: impl Fn(&SourceVersion) -> bool,
    ) -> Option<(SourceVersion, Arc<pm_engine::DecodedImage>, Option<RawColorMeta>)> {
        let pos = self
            .entries
            .iter()
            .position(|(p, v, _, _)| p == path && matches_version(v))?;
        let item = self.entries.remove(pos);
        let out = (item.1, item.2.clone(), item.3.clone());
        self.entries.push(item);
        Some(out)
    }

    #[cfg(test)]
    fn get(
        &mut self,
        path: &std::path::Path,
        version: SourceVersion,
    ) -> Option<(Arc<pm_engine::DecodedImage>, Option<RawColorMeta>)> {
        self.get_matching(path, |v| *v == version)
            .map(|(_, decoded, metadata)| (decoded, metadata))
    }

    pub fn insert(
        &mut self,
        path: PathBuf,
        version: SourceVersion,
        decoded: Arc<pm_engine::DecodedImage>,
        raw_meta: Option<RawColorMeta>,
    ) {
        self.entries.retain(|(p, _, _, _)| p != &path);
        let size = decoded.pixels_f16.len() as u64;
        if size > self.byte_limit { return; }
        while self.entries.len() >= self.capacity ||
            self.entries.iter().map(|e| e.2.pixels_f16.len() as u64).sum::<u64>() > self.byte_limit - size {
            self.entries.remove(0);
        }
        self.entries.push((path, version, decoded, raw_meta));
    }

    #[cfg(feature = "wgpu-backend")]
    pub(crate) fn export_sources(&self) -> Vec<Arc<pm_engine::DecodedImage>> {
        self.entries.iter().map(|entry| entry.2.clone()).collect()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    fn fake_decoded(w: u32, h: u32) -> Arc<pm_engine::DecodedImage> {
        Arc::new(pm_engine::DecodedImage {
            width: w,
            height: h,
            pixels_f16: Vec::new(),
            encoding: pm_render_contract::SourceEncoding::GammaSrgb,
            format: "JPEG".into(),
            exif: pm_engine::decode::ExifInfo::default(),
            as_shot_wb: None,
            optical: None,
        })
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn bounded_export_remote_clone_is_not_capped_to_interactive_halo() {
        use crate::repair::{RepairStroke, RepairMode, CloneBlendMode};
        let (w, h) = (2048, 1024);
        let source: Vec<u8> = (0..w * h).flat_map(|i| if i % w < 600 { [255, 0, 0, 255] } else { [0, 0, 255, 255] }).collect();
        let mut tools = crate::session_state::ManualToolsState::default();
        tools.repair.push_stroke(RepairStroke { mode: RepairMode::Stamp, blend_mode: CloneBlendMode::Normal,
            points: vec![[0.75, 0.5]], radius: 0.02, feather: 0., opacity: 1., source_offset: Some([-0.6, 0.]) }, None);
        let mut full = source.clone(); tools.apply_full(&mut full, w, h, true);
        let mut raster = crate::bounded_export::manual::MemoryRaster { width: w, height: h, pixels: source };
        let host = pm_engine::backend::raw_owned::RawHostBudget::new(64 << 20);
        crate::bounded_export::manual::apply(&tools, &host, &mut raster).unwrap();
        let expected = ((512 * w + 1536) * 4) as usize;
        assert_eq!(&raster.pixels[expected..expected + 4], &full[expected..expected + 4], "remote source x307 must remain red");
        assert_eq!(host.used_bytes(), 0);
    }

    #[test]
    fn decoded_lru_cache_hits_promotes_mru_invalidates_stamp_and_evicts_oldest() {
        let mut cache = DecodedLruCache::with_capacity(2);
        let s1 = SourceVersion { stamp: (100, UNIX_EPOCH + Duration::from_secs(1)), sha256: [1; 32] };
        let s2 = SourceVersion { stamp: (200, UNIX_EPOCH + Duration::from_secs(2)), ..s1 };
        let p1 = PathBuf::from("/tmp/a.arw");
        let p2 = PathBuf::from("/tmp/b.arw");
        let p3 = PathBuf::from("/tmp/c.arw");

        cache.insert(p1.clone(), s1, fake_decoded(10, 10), None);
        cache.insert(p2.clone(), s1, fake_decoded(20, 20), None);
        assert_eq!(cache.len(), 2);

        // Hit p1 -> promotes p1 to MRU so p2 becomes LRU
        let (hit, _) = cache.get(&p1, s1).expect("p1 cache hit");
        assert_eq!(hit.width, 10);
        // Different stamp must miss
        assert!(cache.get(&p1, s2).is_none());

        // Inserting p3 evicts p2 (oldest), keeping p1 and p3
        cache.insert(p3.clone(), s1, fake_decoded(30, 30), None);
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&p2, s1).is_none());
        assert!(cache.get(&p1, s1).is_some());
        assert!(cache.get(&p3, s1).is_some());

        cache.clear();
        assert_eq!(cache.len(), 0);
    }
}

impl LoadedDocument {
    pub fn source_version(&self) -> Option<SourceVersion> {
        Some(SourceVersion { stamp: self.source_stamp?, sha256: self.source_sha256? })
    }

    pub fn clear(&mut self) {
        self.path = None;
        self.decoded = None;
        self.source_stamp = None;
        self.source_sha256 = None;
        *self.custom_masks_need_analysis.get_mut() = false;
        *self
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = [0; 32];
        self.local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.remove_ops_digest = [0; 32];
        self.has_unkeyed_auxiliary_state = false;
        self.dcp_content_sha256 = None;
        self.raw_color_meta = None;
        self.analysis = None;
        self.reopening_analysis = None;
        self.gingiva = Default::default();
        self.analysis_scope = None;
        self.analysis_payload_key = None;
        self.analysis_contract = None;
        self.analysis_version = None;
        self.analysis_install_id = 0;
        self.open_analysis_install_id = None;
        self.analysis_from_cache = false;
        self.hair = Default::default();
        self.export_generation = None;
        self.last_crop = None;
        self.depth_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        *self.depth_map.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    pub fn source_dimensions(&self) -> Result<(u32, u32)> {
        self.decoded
            .as_ref()
            .map(|d| (d.width, d.height))
            .context("no photo loaded")
    }
}

/// Dirty-tracking signatures, DCP profile cache, and base preview frame cache
/// kept synchronized with the active renderer session.
pub(crate) struct RendererSyncState {
    pub active_dcp_key: Option<(String, i32)>,
    pub active_dcp_wb: Option<(i32, i32)>,
    pub active_dcp_stamp: Option<(u64, std::time::SystemTime)>,
    #[cfg(feature = "wgpu-backend")]
    pub raw_owned: crate::pipeline::raw_owned::State,
    pub dcp_cache: HashMap<String, Arc<DcpProfile>>,
    /// Cached 100%-strength linear DCP output `(path, sha256, base_ptr, wb_key, image)` so dragging
    /// `profile_amount` linearly blends in-place instead of re-evaluating 3D HSV/Look/Curve tables.
    pub dcp_100_cache: Option<(
        String,
        Option<[u8; 32]>,
        usize,
        Option<(i32, i32)>,
        Arc<pm_engine::DecodedImage>,
    )>,
    pub preview_hlf: pm_cache::WeakOwnerCache<PhotoAnalysis, Arc<crate::masks::HlfAtlas>>,
    /// None means the selection binding is stale or has never been published.
    pub last_active_face: Option<pm_render_contract::semantics::ActiveFace>,
    pub last_face_protection: Option<crate::retouch::makeup_protect::PortraitProtection>,
    /// A rejected installation may have replaced only part of the accepted analysis.
    pub analysis_rollback: Option<crate::pipeline::AnalysisWrites>,
    pub skin_texture: Option<crate::masks::skin_texture::Published>,
    pub last_geometry_sig: Vec<f32>,
    pub gingiva_key: Option<crate::session::gingiva::GingivaKey>,
    pub body_support_sig: Vec<f32>,
    pub gpu_warp_deferred: bool,
    pub geometry_body_support: Option<pm_ai::warp::BodySupportReport>,
    pub last_optical_lut_sig: Option<u64>,
    pub last_optical_request: Option<pm_engine::optical::OpticalBakeRequest>,
    pub active_optical_lut: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    pub last_relight_sig: Option<(Option<[u8; 32]>, bool, u64, u32)>,
    pub last_relight_hash: Option<u64>,
    pub relight_revision: u64,
    pub active_relight_anchor: Option<[f32; 4]>,
    pub last_curves_sig: String,
    pub active_luts: crate::lut_inputs::LutInputs,
    pub last_local_pro_grading_sig: Option<u64>,
    pub last_global_lut_path: Option<Option<PathBuf>>,
    pub last_ai_color_match_key: Option<(Option<[u8; 32]>, Option<[u8; 32]>)>,
    pub ai_color_match_cache: HashMap<([u8; 32], [u8; 32]), pm_engine::color_match::AiColorMatchData>,
    pub last_global_curves: Option<crate::types::CurveBank>,
    pub last_local_curves: HashMap<u8, crate::types::CurveBank>,
    pub denoise_ready: Option<(u64, u64, [u8; 32])>,
    pub base_preview_cache: Option<(String, u32, u32, Vec<u8>)>,
    pub base_preview_artifact: Option<crate::execution::ArtifactId>,
    pub last_params: Option<pm_engine::AdjustParams>,
}

impl Default for RendererSyncState {
    fn default() -> Self {
        Self {
            active_dcp_key: None,
            active_dcp_wb: None,
            active_dcp_stamp: None,
            #[cfg(feature = "wgpu-backend")]
            raw_owned: crate::pipeline::raw_owned::State::default(),
            dcp_cache: HashMap::new(),
            dcp_100_cache: None,
            preview_hlf: pm_cache::WeakOwnerCache::new(4),
            last_active_face: None,
            last_face_protection: None,
            analysis_rollback: None,
            skin_texture: None,
            last_geometry_sig: Vec::new(),
            gingiva_key: None,
            body_support_sig: Vec::new(),
            gpu_warp_deferred: false,
            geometry_body_support: None,
            last_optical_lut_sig: None,
            last_optical_request: None,
            active_optical_lut: None,
            last_relight_sig: None,
            last_relight_hash: None,
            relight_revision: 0,
            active_relight_anchor: None,
            last_curves_sig: String::new(),
            active_luts: Default::default(),
            last_local_pro_grading_sig: None,
            last_global_lut_path: None,
            last_ai_color_match_key: None,
            ai_color_match_cache: HashMap::new(),
            last_global_curves: None,
            last_local_curves: HashMap::new(),
            denoise_ready: None,
            base_preview_cache: None,
            base_preview_artifact: None,
            last_params: None,
        }
    }
}

impl RendererSyncState {
    /// A source reload replaces the renderer's host copies as well as GPU
    /// residency. An ordinary VRAM trim leaves these signatures valid.
    pub(crate) fn invalidate_source_sidecars(&mut self) {
        self.analysis_rollback = None;
        self.last_optical_lut_sig = None;
        self.last_optical_request = None;
        self.active_optical_lut = None;
        self.last_relight_sig = None;
        self.last_relight_hash = None;
        self.relight_revision = self.relight_revision.wrapping_add(1);
        self.active_relight_anchor = None;
        self.base_preview_cache = None;
        self.base_preview_artifact = None;
    }

    /// Reset per-photo dirty signatures and preview cache while retaining parsed DCP files.
    pub fn reset_for_photo(&mut self) {
        self.active_dcp_key = None;
        self.active_dcp_wb = None;
        self.active_dcp_stamp = None;
        self.dcp_100_cache = None;
        #[cfg(feature = "wgpu-backend")]
        self.raw_owned.reset_for_photo();
        self.last_active_face = None;
        self.last_face_protection = None;
        self.skin_texture = None;
        self.last_geometry_sig.clear();
        self.body_support_sig.clear();
        self.gpu_warp_deferred = false;
        self.geometry_body_support = None;
        self.invalidate_source_sidecars();
        self.last_curves_sig.clear();
        self.active_luts = Default::default();
        self.last_local_pro_grading_sig = None;
        self.last_global_lut_path = None;
        self.last_ai_color_match_key = None;
        self.last_global_curves = None;
        self.last_local_curves.clear();
        self.denoise_ready = None;
        self.last_params = None;
    }

    /// Release all cached DCP profiles as well (used on `Session::close()`).
    pub fn reset_all(&mut self) {
        self.reset_for_photo();
        #[cfg(feature = "wgpu-backend")]
        self.raw_owned.close();
        self.dcp_cache.clear();
        self.ai_color_match_cache.clear();
        self.preview_hlf.clear();
    }
}

/// Interactive manual editing tools (Liquify, Clone/Repair/Poisson Heal, AI Object/Passerby Removal).
#[derive(Default)]
pub(crate) struct ManualToolsState {
    pub liquify: liquify::LiquifyState,
    pub repair: repair::RepairState,
    pub ai_remove: ai_remove::AiRemoveRuntime,
    pub local_ai_models: crate::masks::ai_local::LocalAiModels,
    pub ai_color_matcher: Option<pm_ai::ai_color_match::AiColorMatcher>,
    pub overlay_depth_estimator: std::sync::Mutex<Option<pm_ai::depth::DepthEstimator>>,
}

impl ManualToolsState {
    pub fn reset_for_source(&mut self, width: u32, height: u32) {
        self.liquify.reset_for_source(width, height);
        self.repair.reset();
        self.ai_remove.reset_photo();
    }

    pub fn reset_all(&mut self) {
        self.liquify = liquify::LiquifyState::default();
        self.repair = repair::RepairState::default();
        self.ai_remove.reset_all();
        self.local_ai_models.unload();
        self.ai_color_matcher = None;
        *self.overlay_depth_estimator.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    pub fn is_active(&self) -> bool {
        self.repair.is_active() || self.liquify.is_active()
    }

    /// Apply active repair strokes/AI patches followed by manual Liquify warp to a full frame.
    pub fn apply_full(&mut self, rgba: &mut Vec<u8>, width: u32, height: u32, high_quality: bool) {
        if self.repair.is_active() {
            self.repair.apply_full(rgba, width, height);
        }
        if self.liquify.is_active() {
            *rgba = self
                .liquify
                .warp_rgba_full(rgba, width, height, high_quality);
        }
    }

    /// Liquify samples the repaired image. Trace repairs from its input, not just the output tile.
    pub fn region_fetch(&self, [ox, oy, w, h]: [u32; 4], [full_w, full_h]: [u32; 2],
        [cap_w, cap_h]: [u32; 2]) -> ([u32; 4], bool) {
        let mut pad_l = 0;
        let mut pad_t = 0;
        let mut pad_r = 0;
        let mut pad_b = 0;
        if self.liquify.is_active() {
            // A bilinear displacement is bounded by the texels supporting this tile.
            let (gw, gh) = self.liquify.field_dimensions();
            let (dx, dy) = self.liquify.displacement_planes();
            let support = |start: u32, len: u32, full: u32, grid: u32| {
                let scale = grid as f64 / full as f64;
                let lo = (start as f64 * scale).floor() as usize;
                let hi = ((start + len) as f64 * scale).ceil() as usize;
                lo.saturating_sub(1)..(hi + 1).min(grid as usize)
            };
            let cols = support(ox, w, full_w, gw);
            let (mut left, mut top, mut right, mut bottom) = (0f32, 0f32, 0f32, 0f32);
            for y in support(oy, h, full_h, gh) {
                for x in cols.clone() {
                    let i = y * gw as usize + x;
                    left = left.max(-dx[i]);
                    top = top.max(-dy[i]);
                    right = right.max(dx[i]);
                    bottom = bottom.max(dy[i]);
                }
            }
            if left.max(right).max(top).max(bottom) > 0.0 {
                // Preserve Catmull-Rom taps on both axes. Never shrink a required read
                // to fit the preview cap: the renderer must accept the window or fail.
                let pad = |delta: f32, size: u32| ((delta * size as f32).ceil() as u32).saturating_add(3);
                pad_l = pad(left, full_w).min(ox);
                pad_t = pad(top, full_h).min(oy);
                pad_r = pad(right, full_w).min(full_w.saturating_sub(ox + w));
                pad_b = pad(bottom, full_h).min(full_h.saturating_sub(oy + h));
            }
        }
        let local = [ox - pad_l, oy - pad_t, w + pad_l + pad_r, h + pad_t + pad_b];
        if !self.repair.is_active() { return (local, false); }
        let [x, y, width, height] = local;
        let (l, t, r, b) = self.repair.padding_for_region(x, y, width, height, full_w, full_h);
        let fetch_w = width + l + r;
        let fetch_h = height + t + b;
        if [l + pad_l, t + pad_t, r + pad_r, b + pad_b].into_iter().any(|p| p > 2048)
            || fetch_w > cap_w || fetch_h > cap_h
            || u64::from(fetch_w) * u64::from(fetch_h) > pm_render_contract::MAX_PREVIEW_PIXELS
        {
            return (local, true);
        }
        ([x - l, y - t, fetch_w, fetch_h], false)
    }
}
