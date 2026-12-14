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

/// Currently opened photograph, decoded pixel buffer, RAW metadata, and AI analysis.
#[derive(Default)]
pub(crate) struct LoadedDocument {
    pub path: Option<PathBuf>,
    pub decoded: Option<Arc<pm_engine::DecodedImage>>,
    pub source_stamp: Option<(u64, std::time::SystemTime)>,
    pub source_sha256: Option<[u8; 32]>,
    pub custom_masks_digest: std::sync::Mutex<[u8; 32]>,
    pub remove_ops_digest: [u8; 32],
    pub has_unkeyed_auxiliary_state: bool,
    pub dcp_content_sha256: Option<[u8; 32]>,
    pub raw_color_meta: Option<RawColorMeta>,
    pub analysis: Option<Arc<PhotoAnalysis>>,
    pub analysis_scope: Option<pm_ai::analyzer::AnalysisScope>,
    pub analysis_payload_key: Option<String>,
    pub analysis_contract: Option<crate::execution::InstalledAnalysisContract>,
    pub last_crop: Option<pm_engine::crop::CropSettings>,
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
}

impl Default for DecodedLruCache {
    fn default() -> Self {
        Self::with_capacity(4)
    }
}

impl DecodedLruCache {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn has_candidate(&self, path: &std::path::Path, stamp: (u64, std::time::SystemTime)) -> bool {
        self.entries.iter().any(|(p, v, _, _)| p == path && v.stamp == stamp)
    }

    pub fn get(
        &mut self,
        path: &std::path::Path,
        version: SourceVersion,
    ) -> Option<(Arc<pm_engine::DecodedImage>, Option<RawColorMeta>)> {
        let pos = self
            .entries
            .iter()
            .position(|(p, v, _, _)| p == path && *v == version)?;
        let item = self.entries.remove(pos);
        let out = (item.2.clone(), item.3.clone());
        self.entries.push(item);
        Some(out)
    }

    pub fn insert(
        &mut self,
        path: PathBuf,
        version: SourceVersion,
        decoded: Arc<pm_engine::DecodedImage>,
        raw_meta: Option<RawColorMeta>,
    ) {
        self.entries.retain(|(p, _, _, _)| p != &path);
        while self.entries.len() >= self.capacity {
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
        *self
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = [0; 32];
        self.remove_ops_digest = [0; 32];
        self.has_unkeyed_auxiliary_state = false;
        self.dcp_content_sha256 = None;
        self.raw_color_meta = None;
        self.analysis = None;
        self.analysis_scope = None;
        self.analysis_payload_key = None;
        self.analysis_contract = None;
        self.last_crop = None;
    }

    pub fn source_dimensions(&self) -> Result<(u32, u32)> {
        self.decoded
            .as_ref()
            .map(|d| (d.width, d.height))
            .context("no photo loaded")
    }
}

/// Dirty-tracking signatures, DCP profile cache, and base preview frame cache
/// kept synchronized with the active Halide renderer session.
pub(crate) struct RendererSyncState {
    pub active_dcp_key: Option<(String, i32)>,
    pub active_dcp_stamp: Option<(u64, std::time::SystemTime)>,
    #[cfg(feature = "wgpu-backend")]
    pub raw_owned: crate::pipeline::raw_owned::State,
    pub dcp_cache: HashMap<String, Arc<DcpProfile>>,
    pub last_active_face: f32,
    pub last_geometry_sig: Vec<f32>,
    pub geometry_body_support: Option<pm_ai::warp::BodySupportReport>,
    pub last_curves_sig: String,
    pub last_global_curves: Option<crate::types::CurveBank>,
    pub last_local_curves: HashMap<u8, crate::types::CurveBank>,
    pub denoise_ready: Option<(u64, u64)>,
    pub base_preview_cache: Option<(String, u32, u32, Vec<u8>)>,
    pub base_preview_artifact: Option<crate::execution::ArtifactId>,
    pub last_params: Option<pm_engine::AdjustParams>,
}

impl Default for RendererSyncState {
    fn default() -> Self {
        Self {
            active_dcp_key: None,
            active_dcp_stamp: None,
            #[cfg(feature = "wgpu-backend")]
            raw_owned: crate::pipeline::raw_owned::State::default(),
            dcp_cache: HashMap::new(),
            last_active_face: -2.0,
            last_geometry_sig: Vec::new(),
            geometry_body_support: None,
            last_curves_sig: String::new(),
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
    /// Reset per-photo dirty signatures and preview cache while retaining parsed DCP files.
    pub fn reset_for_photo(&mut self) {
        self.active_dcp_key = None;
        self.active_dcp_stamp = None;
        #[cfg(feature = "wgpu-backend")]
        self.raw_owned.reset_for_photo();
        self.last_active_face = -2.0;
        self.last_geometry_sig.clear();
        self.geometry_body_support = None;
        self.last_curves_sig.clear();
        self.last_global_curves = None;
        self.last_local_curves.clear();
        self.denoise_ready = None;
        self.base_preview_cache = None;
        self.last_params = None;
    }

    /// Release all cached DCP profiles as well (used on `Session::close()`).
    pub fn reset_all(&mut self) {
        self.reset_for_photo();
        #[cfg(feature = "wgpu-backend")]
        self.raw_owned.close();
        self.dcp_cache.clear();
    }
}

/// Interactive manual editing tools (Liquify, Clone/Repair/Poisson Heal, AI Object/Passerby Removal).
#[derive(Default)]
pub(crate) struct ManualToolsState {
    pub liquify: liquify::LiquifyState,
    pub repair: repair::RepairState,
    pub ai_remove: ai_remove::AiRemoveRuntime,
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

    /// Apply active repair strokes/AI patches followed by manual Liquify warp to a region tile.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_region(
        &mut self,
        rgba: &mut Vec<u8>,
        width: u32,
        height: u32,
        origin_x: u32,
        origin_y: u32,
        full_w: u32,
        full_h: u32,
        high_quality: bool,
    ) {
        if self.repair.is_active() {
            self.repair
                .apply_region(rgba, width, height, origin_x, origin_y, full_w, full_h);
        }
        if self.liquify.is_active() {
            *rgba = self.liquify.warp_rgba_region(
                rgba,
                width,
                height,
                origin_x,
                origin_y,
                full_w,
                full_h,
                high_quality,
            );
        }
    }

    /// Compute combined asymmetric pixel padding `(pad_l, pad_t, pad_r, pad_b)` for a 100% zoom
    /// region tile so cross-boundary clone sampling and liquify displacements stay artifact-free.
    #[allow(clippy::too_many_arguments)]
    pub fn padding_for_region(
        &self,
        ox: u32,
        oy: u32,
        w: u32,
        h: u32,
        full_w: u32,
        full_h: u32,
        cap_w: u32,
        cap_h: u32,
    ) -> (u32, u32, u32, u32) {
        let (mut pad_l, mut pad_t, mut pad_r, mut pad_b) = (0u32, 0u32, 0u32, 0u32);
        if self.repair.is_active() {
            let (rl, rt, rr, rb) = self.repair.padding_for_region(ox, oy, w, h, full_w, full_h);
            pad_l = pad_l.max(rl.min(2048));
            pad_t = pad_t.max(rt.min(2048));
            pad_r = pad_r.max(rr.min(2048));
            pad_b = pad_b.max(rb.min(2048));
        }
        if self.liquify.is_active() {
            let (max_du, max_dv) = self.liquify.max_displacement_uv();
            if max_du > 1e-6 || max_dv > 1e-6 {
                let px = ((max_du * full_w as f32).ceil() as u32 + 4).min(192);
                let py = ((max_dv * full_h as f32).ceil() as u32 + 4).min(192);
                pad_l = pad_l.max(px);
                pad_r = pad_r.max(px);
                pad_t = pad_t.max(py);
                pad_b = pad_b.max(py);
            }
        }
        pad_l = pad_l.min(ox);
        pad_t = pad_t.min(oy);
        pad_r = pad_r.min(full_w.saturating_sub(ox + w));
        pad_b = pad_b.min(full_h.saturating_sub(oy + h));

        let max_extra_w = cap_w.saturating_sub(w);
        if pad_l + pad_r > max_extra_w {
            let scale = max_extra_w as f64 / (pad_l + pad_r).max(1) as f64;
            pad_l = ((pad_l as f64) * scale).floor() as u32;
            pad_r = max_extra_w.saturating_sub(pad_l).min(pad_r);
        }
        let max_extra_h = cap_h.saturating_sub(h);
        if pad_t + pad_b > max_extra_h {
            let scale = max_extra_h as f64 / (pad_t + pad_b).max(1) as f64;
            pad_t = ((pad_t as f64) * scale).floor() as u32;
            pad_b = max_extra_h.saturating_sub(pad_t).min(pad_b);
        }
        while u64::from(w + pad_l + pad_r) * u64::from(h + pad_t + pad_b)
            > pm_render_contract::MAX_PREVIEW_PIXELS
            && (pad_l > 0 || pad_r > 0 || pad_t > 0 || pad_b > 0)
        {
            pad_l /= 2;
            pad_r /= 2;
            pad_t /= 2;
            pad_b /= 2;
        }
        (pad_l, pad_t, pad_r, pad_b)
    }
}
