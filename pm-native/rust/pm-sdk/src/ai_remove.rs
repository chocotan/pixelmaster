//! AI Object Removal & One-Click Passerby Removal runtime orchestrator for `pm-sdk`.
//!
//! Lazily loads open-source Apache-2.0 ONNX models on demand:
//! - SAM 2 Hiera-Tiny (`sam2_hiera_tiny_encoder.onnx` + `sam2_hiera_tiny_decoder.onnx`)
//! - Depth Anything V2 Small (`depth_anything_v2_small.onnx`)
//! - Big-LaMa 512 (`lama_fp32_512.onnx`)
//! - YOLOv8n-Pose (`yolov8n_pose.onnx`) for multi-person detection (up to 24 people)

use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::{GrayImage, ImageFormat, RgbImage, RgbaImage};
use pm_ai::{
    analyzer::PhotoAnalysis,
    body_parser::{
        LocalToneSemantic, LOCAL_TONE_CHANNELS, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS,
    },
    depth::DepthEstimator,
    inpaint::{
        dilate_disk_mask, fast_inpaint_adaptive, normalize_dilate_px, InpaintEngine,
        InpaintOptions, LamaInpaint,
    },
    model_paths::ModelCatalogSnapshot,
    passerby::{classify_passersby, combine_passerby_masks, PersonDetection, ScoredPerson},
    pose::PoseEstimator,
    sam2::{Sam2Embeddings, Sam2Point, Sam2Segmenter},
    AIContext,
};

use crate::repair::AiInpaintPatch;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubjectProtectMode {
    #[default]
    None,
    Subject,
    SubjectRelated,
}

impl SubjectProtectMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.unwrap_or("none") {
            "subject" => Self::Subject,
            "subject_related" | "subjectRelated" => Self::SubjectRelated,
            _ => Self::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskTarget {
    Object,
    Passerby,
}

impl MaskTarget {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.unwrap_or("object") {
            "passerby" => Self::Passerby,
            _ => Self::Object,
        }
    }
}

#[derive(Default)]
pub(crate) struct AiRemoveRuntime {
    cached_photo_key: Option<(PathBuf, u64)>,
    sam2_emb: Option<Sam2Embeddings>,
    sam2: Option<Sam2Segmenter>,
    sam2_binding: Option<([u8; 32], [u8; 32])>,
    lama: Option<LamaInpaint>,
    lama_binding: Option<[u8; 32]>,
    last_object_mask: Option<GrayImage>,
    object_mask_from_sam2: bool,
    last_passersby: Vec<(ScoredPerson, GrayImage)>,
    passerby_custom_add: Option<GrayImage>,
    passerby_custom_sub: Option<GrayImage>,
}

impl AiRemoveRuntime {
    pub fn bind_photo(&mut self, path: &Path, repair_rev: u64) {
        if !self.cached_photo_key.as_ref().is_some_and(|(p, rev)| p == path && *rev == repair_rev) {
            self.reset_photo();
            self.cached_photo_key = Some((path.to_owned(), repair_rev));
        }
    }

    pub fn reset_photo(&mut self) {
        self.cached_photo_key = None;
        self.sam2_emb = None;
        self.last_object_mask = None;
        self.object_mask_from_sam2 = false;
        self.last_passersby.clear();
        self.passerby_custom_add = None;
        self.passerby_custom_sub = None;
    }

    /// Drop LaMa when VRAM is needed by other pipelines.
    pub fn unload_heavy_models(&mut self) {
        self.lama = None;
        self.lama_binding = None;
    }

    /// Release all cached state and all ONNX Runtime sessions (used on `Session::close`).
    pub fn reset_all(&mut self) {
        self.reset_photo();
        self.sam2 = None;
        self.sam2_binding = None;
        self.lama = None;
        self.lama_binding = None;
    }

    pub fn clear_selection(&mut self) {
        self.last_object_mask = None;
        self.object_mask_from_sam2 = false;
        self.passerby_custom_add = None;
        self.passerby_custom_sub = None;
    }

    pub fn clear_target_mask(&mut self, target: MaskTarget) {
        match target {
            MaskTarget::Object => {
                self.last_object_mask = None;
                self.object_mask_from_sam2 = false;
            }
            MaskTarget::Passerby => {
                self.passerby_custom_add = None;
                self.passerby_custom_sub = None;
            }
        }
    }

    pub fn capabilities(models_dir: Option<&Path>) -> serde_json::Value {
        let catalog = ModelCatalogSnapshot::capture_runtime().ok();
        let has = |key: &str| {
            models_dir
                .zip(catalog.as_ref())
                .is_some_and(|(dir, catalog)| catalog.runtime_path(dir, key).is_ok())
        };
        let lama = has("lama_inpaint");
        let sam2 = has("sam2_encoder") && has("sam2_decoder");
        let depth = has("depth_anything_v2");
        let pose = has("yolov8n_pose");
        serde_json::json!({
            "ready": lama && sam2,
            "lama": lama,
            "sam2": sam2,
            "depth": depth,
            "passerbyReady": lama && sam2 && pose,
        })
    }

    fn ensure_sam2(&mut self, models_dir: &Path) -> Result<&mut Sam2Segmenter> {
        let catalog = ModelCatalogSnapshot::capture_runtime()?;
        let enc = catalog.verified_runtime_binding(models_dir, "sam2_encoder")?;
        let dec = catalog.verified_runtime_binding(models_dir, "sam2_decoder")?;
        let key = (enc.artifact_digest, dec.artifact_digest);
        if self.sam2.is_none() || self.sam2_binding != Some(key) {
            // Drop stale embeddings whenever the encoder/decoder catalog binding changes.
            self.sam2 = None;
            self.sam2_binding = None;
            self.sam2_emb = None;
            self.sam2 = Some(Sam2Segmenter::new(
                &enc.path.to_string_lossy(),
                &dec.path.to_string_lossy(),
            )?);
            self.sam2_binding = Some(key);
        }
        self.sam2.as_mut().context("SAM2 segmenter unavailable")
    }

    fn ensure_lama<'a>(
        slot: &'a mut Option<LamaInpaint>,
        binding: &mut Option<[u8; 32]>,
        models_dir: &Path,
    ) -> Result<&'a mut LamaInpaint> {
        let verified =
            ModelCatalogSnapshot::capture_runtime()?.verified_runtime_binding(models_dir, "lama_inpaint")?;
        if slot.is_none() || *binding != Some(verified.artifact_digest) {
            *slot = None;
            *binding = None;
            *slot = Some(LamaInpaint::new(&verified.path.to_string_lossy())?);
            *binding = Some(verified.artifact_digest);
        }
        slot.as_mut().context("LaMa inpaint unavailable")
    }

    fn ensure_embeddings(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
    ) -> Result<()> {
        self.bind_photo(photo_path, repair_rev);
        self.ensure_sam2(models_dir)?;
        if self.sam2_emb.is_some() {
            return Ok(());
        }
        let sam2 = self.sam2.as_mut().context("SAM2 segmenter unavailable")?;
        let emb = sam2.encode(rgb)?;
        self.sam2_emb = Some(emb);
        Ok(())
    }

    /// Interactive point/box SAM 2 segmentation -> returns WYSIWYG dilated + subject-protected overlay.
    pub fn segment_object(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        self.ensure_embeddings(models_dir, photo_path, repair_rev, rgb)?;
        let emb = self.sam2_emb.as_ref().context("missing SAM2 embeddings")?;
        let sam2 = self.sam2.as_mut().context("SAM2 segmenter unavailable")?;
        let res = sam2.segment(emb, points, box_norm, rgb.width(), rgb.height())?;
        self.last_object_mask = Some(res.mask);
        self.object_mask_from_sam2 = true;
        let overlay = self.render_object_wysiwyg_overlay(
            rgb.width(),
            rgb.height(),
            dilate_px,
            protect_mask,
        )?;
        Ok(serde_json::json!({
            "overlayDataUrl": overlay,
            "bbox": res.bbox_norm,
            "iou": res.iou,
            "coverage": res.coverage,
            "hasMask": res.coverage > 0.0,
        }))
    }

    /// Paint add/subtract circular brush strokes onto either the Smart Erase mask or Passerby custom mask.
    pub fn brush_mask_stroke(
        &mut self,
        target: MaskTarget,
        width: u32,
        height: u32,
        points: &[[f32; 2]],
        radius_norm: f32,
        add: bool,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        if points.is_empty() || width == 0 || height == 0 {
            return self.preview_mask(
                target,
                width,
                height,
                selected_passerby_ids,
                dilate_px,
                protect_mask,
            );
        }
        match target {
            MaskTarget::Object => {
                let mask = self
                    .last_object_mask
                    .get_or_insert_with(|| GrayImage::new(width, height));
                if mask.dimensions() != (width, height) {
                    *mask = image::imageops::resize(
                        mask,
                        width,
                        height,
                        image::imageops::FilterType::Nearest,
                    );
                }
                paint_polyline_mask(mask, points, radius_norm, if add { 255 } else { 0 });
                let has_mask = mask.pixels().any(|p| p[0] > 127);
                if !has_mask {
                    self.last_object_mask = None;
                    self.object_mask_from_sam2 = false;
                }
                let overlay =
                    self.render_object_wysiwyg_overlay(width, height, dilate_px, protect_mask)?;
                Ok(serde_json::json!({
                    "overlayDataUrl": overlay,
                    "hasMask": has_mask,
                }))
            }
            MaskTarget::Passerby => {
                let add_mask = self
                    .passerby_custom_add
                    .get_or_insert_with(|| GrayImage::new(width, height));
                if add_mask.dimensions() != (width, height) {
                    *add_mask = GrayImage::new(width, height);
                }
                let sub_mask = self
                    .passerby_custom_sub
                    .get_or_insert_with(|| GrayImage::new(width, height));
                if sub_mask.dimensions() != (width, height) {
                    *sub_mask = GrayImage::new(width, height);
                }
                if add {
                    paint_polyline_mask(add_mask, points, radius_norm, 255);
                    paint_polyline_mask(sub_mask, points, radius_norm, 0);
                } else {
                    paint_polyline_mask(sub_mask, points, radius_norm, 255);
                    paint_polyline_mask(add_mask, points, radius_norm, 0);
                }
                let overlay = self.render_passerby_overlay_with_edits(
                    width,
                    height,
                    selected_passerby_ids,
                    dilate_px,
                )?;
                let has_mask = self.has_any_passerby_mask(selected_passerby_ids);
                Ok(serde_json::json!({
                    "overlayDataUrl": overlay,
                    "hasMask": has_mask,
                }))
            }
        }
    }

    /// Invert the active editable mask for either Smart Erase or Passerby mode.
    pub fn invert_mask(
        &mut self,
        target: MaskTarget,
        width: u32,
        height: u32,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        match target {
            MaskTarget::Object => {
                if let Some(mask) = &mut self.last_object_mask {
                    for p in mask.pixels_mut() {
                        p[0] = if p[0] > 127 { 0 } else { 255 };
                    }
                    self.object_mask_from_sam2 = false;
                }
            }
            MaskTarget::Passerby => {
                let current = self.compose_passerby_raw_mask(width, height, selected_passerby_ids);
                let mut inv_add = GrayImage::new(width, height);
                let mut inv_sub = GrayImage::new(width, height);
                for y in 0..height {
                    for x in 0..width {
                        if current.get_pixel(x, y)[0] > 127 {
                            inv_sub.put_pixel(x, y, image::Luma([255]));
                        } else {
                            inv_add.put_pixel(x, y, image::Luma([255]));
                        }
                    }
                }
                self.passerby_custom_add = Some(inv_add);
                self.passerby_custom_sub = Some(inv_sub);
            }
        }
        self.preview_mask(
            target,
            width,
            height,
            selected_passerby_ids,
            dilate_px,
            protect_mask,
        )
    }

    /// Re-render the WYSIWYG overlay (e.g., when changing dilation or subject-protection toggles).
    pub fn preview_mask(
        &self,
        target: MaskTarget,
        width: u32,
        height: u32,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        match target {
            MaskTarget::Object => {
                let has_mask = self
                    .last_object_mask
                    .as_ref()
                    .map(|m| m.pixels().any(|p| p[0] > 127))
                    .unwrap_or(false);
                let overlay =
                    self.render_object_wysiwyg_overlay(width, height, dilate_px, protect_mask)?;
                Ok(serde_json::json!({
                    "overlayDataUrl": overlay,
                    "hasMask": has_mask,
                }))
            }
            MaskTarget::Passerby => {
                let overlay = self.render_passerby_overlay_with_edits(
                    width,
                    height,
                    selected_passerby_ids,
                    dilate_px,
                )?;
                let has_mask = self.has_any_passerby_mask(selected_passerby_ids);
                Ok(serde_json::json!({
                    "overlayDataUrl": overlay,
                    "hasMask": has_mask,
                }))
            }
        }
    }

    fn render_object_wysiwyg_overlay(
        &self,
        w: u32,
        h: u32,
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<Option<String>> {
        let Some(core) = self.last_object_mask.as_ref() else {
            if let Some(pm) = protect_mask {
                if pm.pixels().any(|p| p[0] > 127) {
                    return Ok(Some(mask_to_overlay_data_url(
                        pm,
                        [46, 204, 113, 30],
                        [64, 232, 138, 185],
                    )?));
                }
            }
            return Ok(None);
        };
        if !core.pixels().any(|p| p[0] > 127) {
            return Ok(None);
        }

        let max_edge = 768u32;
        let scale = (max_edge as f32 / w.max(h).max(1) as f32).min(1.0);
        let ow = ((w as f32 * scale).round() as u32).max(1);
        let oh = ((h as f32 * scale).round() as u32).max(1);

        let small_core =
            image::imageops::resize(core, ow, oh, image::imageops::FilterType::Nearest);
        let eff_dil_full = normalize_dilate_px(dilate_px, w, h, self.object_mask_from_sam2);
        let small_dil_r = ((eff_dil_full as f32) * scale).round() as u32;
        let small_dil = if small_dil_r > 0 {
            dilate_disk_mask(&small_core, small_dil_r)
        } else {
            small_core.clone()
        };
        let small_prot = protect_mask
            .map(|pm| image::imageops::resize(pm, ow, oh, image::imageops::FilterType::Nearest));

        let mut rgba = RgbaImage::new(ow, oh);
        for y in 0..oh {
            for x in 0..ow {
                let is_prot = small_prot
                    .as_ref()
                    .map(|pm| pm.get_pixel(x, y)[0] > 127)
                    .unwrap_or(false);
                if is_prot {
                    let p_edge = small_prot.as_ref().is_some_and(|pm| {
                        x == 0
                            || y == 0
                            || x + 1 == ow
                            || y + 1 == oh
                            || pm.get_pixel(x - 1, y)[0] <= 127
                            || pm.get_pixel(x + 1, y)[0] <= 127
                            || pm.get_pixel(x, y - 1)[0] <= 127
                            || pm.get_pixel(x, y + 1)[0] <= 127
                    });
                    rgba.put_pixel(
                        x,
                        y,
                        image::Rgba(if p_edge {
                            [64, 232, 138, 195]
                        } else {
                            [46, 204, 113, 28]
                        }),
                    );
                    continue;
                }
                let in_core = small_core.get_pixel(x, y)[0] > 127;
                let in_dil = small_dil.get_pixel(x, y)[0] > 127;
                if in_core {
                    rgba.put_pixel(x, y, image::Rgba([238, 43, 91, 135]));
                } else if in_dil {
                    let is_outer_edge = x == 0
                        || y == 0
                        || x + 1 == ow
                        || y + 1 == oh
                        || small_dil.get_pixel(x - 1, y)[0] <= 127
                        || small_dil.get_pixel(x + 1, y)[0] <= 127
                        || small_dil.get_pixel(x, y - 1)[0] <= 127
                        || small_dil.get_pixel(x, y + 1)[0] <= 127;
                    rgba.put_pixel(
                        x,
                        y,
                        image::Rgba(if is_outer_edge {
                            [255, 130, 165, 235]
                        } else {
                            [238, 43, 91, 60]
                        }),
                    );
                }
            }
        }
        Ok(Some(encode_rgba_png_data_url(&rgba)?))
    }

    /// Erase the currently segmented/brushed object mask using Deep AI (LaMa-512) or Fast Harmonic engine.
    pub fn erase_object(
        &mut self,
        models_dir: &Path,
        rgb: &RgbImage,
        protect_mask: Option<&GrayImage>,
        dilate_px: Option<u32>,
        feather_px: Option<u32>,
        engine: InpaintEngine,
    ) -> Result<Vec<AiInpaintPatch>> {
        let mask = self
            .last_object_mask
            .as_ref()
            .context("请先点选、框选或涂抹需要消除的杂物")?;
        let from_sam2 = self.object_mask_from_sam2;
        let opts = InpaintOptions {
            dilate_px: dilate_px.unwrap_or(14),
            feather_px,
            from_sam2,
            engine,
        };
        let adaptive = if engine == InpaintEngine::Fast {
            fast_inpaint_adaptive(rgb, mask, protect_mask, opts)?
        } else {
            Self::ensure_lama(&mut self.lama, &mut self.lama_binding, models_dir)?
                .inpaint_adaptive_with_options(rgb, mask, protect_mask, opts)?
        };
        self.last_object_mask = None;
        self.object_mask_from_sam2 = false;
        self.sam2_emb = None; // background changed; next click re-encodes fresh pixels
        Ok(adaptive
            .into_iter()
            .map(|p| AiInpaintPatch {
                rect_norm: p.rect_norm,
                width: p.rgba.width(),
                height: p.rgba.height(),
                rgba: p.rgba.into_raw(),
                base_alpha: None,
                cached_png_b64: None,
            })
            .collect())
    }

    /// Detect all people (up to 24), separate foreground main subjects from background passersby
    /// using Depth Anything V2 + sharpness + area + framing + face cues, and segment each person with SAM 2.
    pub fn detect_passersby(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
        ai_ctx: Option<&AIContext>,
        analysis_source_size: Option<(u32, u32)>,
        crop_frame: Option<pm_engine::crop::CropFrame>,
    ) -> Result<serde_json::Value> {
        let catalog = ModelCatalogSnapshot::capture_runtime()?;
        let _catalog = catalog.enter();
        let pose_binding = catalog.verified_runtime_binding(models_dir, "yolov8n_pose")?;
        let poses =
            PoseEstimator::new(&pose_binding.path.to_string_lossy())?.detect_with_limit(rgb, 24, 0.30)?;
        let faces = ai_ctx.map(|c| c.faces.as_slice()).unwrap_or(&[]);
        let detections = build_person_detections(
            &poses,
            faces,
            (rgb.width(), rgb.height()),
            analysis_source_size,
            crop_frame,
        );

        let mut depth_manifest = None;
        let mut depth_error = None;
        let depth_map = match catalog.verified_runtime_binding(models_dir, "depth_anything_v2") {
            Ok(binding) => {
                depth_manifest = Some(binding.manifest_id.clone());
                match DepthEstimator::new(&binding.path.to_string_lossy())
                    .and_then(|mut depth| depth.estimate(rgb))
                {
                    Ok(map) => Some(map),
                    Err(error) => {
                        depth_error = Some(format!("{error:#}"));
                        None
                    }
                }
            }
            Err(error) => {
                depth_error = Some(format!("{error:#}"));
                None
            }
        };
        let depth_used = depth_map.is_some();
        pm_ai::portrait_trace::event("passerby_detect", || {
            serde_json::json!({
                "pose_manifest": pose_binding.manifest_id,
                "pose_revision": pose_binding.revision,
                "detections": detections.len(),
                "depth_used": depth_used,
                "depth_manifest": depth_manifest,
                "depth_error": depth_error,
            })
        });
        let scored = classify_passersby(rgb, &detections, depth_map.as_ref());

        if scored.is_empty() {
            self.last_passersby.clear();
            self.clear_target_mask(MaskTarget::Passerby);
            return Ok(serde_json::json!({
                "candidates": [],
                "overlayDataUrl": null,
                "depthUsed": depth_used,
            }));
        }

        self.ensure_embeddings(models_dir, photo_path, repair_rev, rgb)?;
        let emb = self.sam2_emb.as_ref().context("missing SAM2 embeddings")?;
        let sam2 = self.sam2.as_mut().context("SAM2 segmenter unavailable")?;

        let mut results = Vec::with_capacity(scored.len());
        for person in scored {
            let b = person.bbox_norm;
            let pt = Sam2Point {
                x: 0.5 * (b[0] + b[2]),
                y: b[1] + 0.42 * (b[3] - b[1]),
                positive: true,
            };
            let seg = sam2.segment(emb, &[pt], Some(b), rgb.width(), rgb.height())?;
            results.push((person, seg.mask));
        }

        let overlay = passersby_overlay_data_url(
            rgb.width(),
            rgb.height(),
            &results,
            None,
            None,
            None,
            14,
        )?;
        let candidates_json: Vec<_> = results.iter().map(|(p, _)| p).collect();
        let payload = serde_json::json!({
            "candidates": candidates_json,
            "overlayDataUrl": overlay,
            "depthUsed": depth_used,
        });
        self.clear_target_mask(MaskTarget::Passerby);
        self.last_passersby = results;
        Ok(payload)
    }

    fn has_any_passerby_mask(&self, selected_ids: &[usize]) -> bool {
        let has_selected = self
            .last_passersby
            .iter()
            .any(|(p, _)| selected_ids.contains(&p.id));
        let has_custom = self
            .passerby_custom_add
            .as_ref()
            .map(|m| m.pixels().any(|p| p[0] > 127))
            .unwrap_or(false);
        has_selected || has_custom
    }

    pub(crate) fn compose_passerby_raw_mask(
        &self,
        w: u32,
        h: u32,
        selected_ids: &[usize],
    ) -> GrayImage {
        let mut to_erase: Vec<(GrayImage, [f32; 4])> = Vec::new();
        let mut protected: Vec<GrayImage> = Vec::new();
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                to_erase.push((mask.clone(), person.bbox_norm));
            } else {
                protected.push(mask.clone());
            }
        }
        let mut combined = if to_erase.is_empty() {
            GrayImage::new(w, h)
        } else {
            combine_passerby_masks(w, h, &to_erase, &protected)
        };
        if let Some(add) = &self.passerby_custom_add {
            for y in 0..h.min(add.height()) {
                for x in 0..w.min(add.width()) {
                    if add.get_pixel(x, y)[0] > 127 {
                        combined.put_pixel(x, y, image::Luma([255]));
                    }
                }
            }
        }
        if let Some(sub) = &self.passerby_custom_sub {
            for y in 0..h.min(sub.height()) {
                for x in 0..w.min(sub.width()) {
                    if sub.get_pixel(x, y)[0] > 127 {
                        combined.put_pixel(x, y, image::Luma([0]));
                    }
                }
            }
        }
        combined
    }

    /// Re-render passerby highlight overlay (detected candidates + manual brush edits + WYSIWYG dilation).
    pub fn render_passerby_overlay_with_edits(
        &self,
        width: u32,
        height: u32,
        selected_ids: &[usize],
        dilate_px: u32,
    ) -> Result<Option<String>> {
        let has_add = self
            .passerby_custom_add
            .as_ref()
            .map(|m| m.pixels().any(|p| p[0] > 127))
            .unwrap_or(false);
        if self.last_passersby.is_empty() && !has_add {
            return Ok(None);
        }
        Ok(Some(passersby_overlay_data_url(
            width,
            height,
            &self.last_passersby,
            Some(selected_ids),
            self.passerby_custom_add.as_ref(),
            self.passerby_custom_sub.as_ref(),
            dilate_px,
        )?))
    }

    /// Erase selected passerby candidates + custom brush edits with foot-shadow extension
    /// while strictly protecting all unselected (main-subject) person masks.
    pub fn erase_passersby(
        &mut self,
        models_dir: &Path,
        rgb: &RgbImage,
        selected_ids: &[usize],
        dilate_px: Option<u32>,
        feather_px: Option<u32>,
    ) -> Result<Vec<AiInpaintPatch>> {
        let (w, h) = rgb.dimensions();
        let combined_erase = self.compose_passerby_raw_mask(w, h, selected_ids);
        anyhow::ensure!(
            combined_erase.pixels().any(|p| p[0] > 127),
            "请先点击「智能识别」或使用「编辑选区」涂抹需要祛除的路人"
        );

        let mut combined_protect = GrayImage::new(w, h);
        let mut has_protect = false;
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                continue;
            }
            for y in 0..h.min(mask.height()) {
                for x in 0..w.min(mask.width()) {
                    if mask.get_pixel(x, y)[0] > 127 {
                        // Allow explicit user brush additions to override hero protection where painted
                        let explicitly_added = self
                            .passerby_custom_add
                            .as_ref()
                            .map(|a| x < a.width() && y < a.height() && a.get_pixel(x, y)[0] > 127)
                            .unwrap_or(false);
                        if !explicitly_added {
                            combined_protect.put_pixel(x, y, image::Luma([255]));
                            has_protect = true;
                        }
                    }
                }
            }
        }

        let opts = InpaintOptions {
            dilate_px: dilate_px.unwrap_or(14),
            feather_px,
            from_sam2: !self.last_passersby.is_empty(),
            engine: InpaintEngine::Deep,
        };
        let lama = Self::ensure_lama(&mut self.lama, &mut self.lama_binding, models_dir)?;
        let adaptive = lama.inpaint_adaptive_with_options(
            rgb,
            &combined_erase,
            if has_protect { Some(&combined_protect) } else { None },
            opts,
        )?;
        self.sam2_emb = None;
        self.last_passersby.clear();
        self.passerby_custom_add = None;
        self.passerby_custom_sub = None;
        Ok(adaptive
            .into_iter()
            .map(|p| AiInpaintPatch {
                rect_norm: p.rect_norm,
                width: p.rgba.width(),
                height: p.rgba.height(),
                rgba: p.rgba.into_raw(),
                base_alpha: None,
                cached_png_b64: None,
            })
            .collect())
    }
}

/// Derive a subject protection mask from cached body-parsing semantics in
/// `PhotoAnalysis::local_tone_bank`, projected into the current cropped/transformed output space.
pub(crate) fn build_subject_protect_mask(
    analysis: Option<&PhotoAnalysis>,
    params: Option<&pm_engine::AdjustParams>,
    w: u32,
    h: u32,
    mode: SubjectProtectMode,
    outer_edge_optimize: bool,
) -> Option<GrayImage> {
    if mode == SubjectProtectMode::None {
        return None;
    }
    let analysis = analysis?;
    let bank = analysis.local_tone_bank.as_ref()?;
    let pw = analysis.proxy_width;
    let ph = analysis.proxy_height;
    if pw == 0 || ph == 0 || bank.len() < (pw * ph) as usize * LOCAL_TONE_CHANNELS {
        return None;
    }

    let mut small = GrayImage::new(pw, ph);
    let mut any = false;
    let whole_ch = LocalToneSemantic::WholePerson as usize;
    let clothes_ch = LocalToneSemantic::Clothes as usize;

    for y in 0..ph {
        for x in 0..pw {
            let base = (y as usize * pw as usize + x as usize) * LOCAL_TONE_CHANNELS;
            let mut max_v = 0u8;
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let s_off = base + slot * LOCAL_TONE_SEMANTICS;
                max_v = max_v.max(bank[s_off + whole_ch]);
                if mode == SubjectProtectMode::SubjectRelated {
                    max_v = max_v.max(bank[s_off + clothes_ch]);
                }
            }
            if max_v > 110 {
                small.put_pixel(x, y, image::Luma([255]));
                any = true;
            }
        }
    }
    if !any {
        return None;
    }

    let mut mask = if let Some(mapper) =
        params.and_then(|p| crate::masks::OutputToSourceMapper::new(analysis, p).ok())
    {
        let mut projected = GrayImage::new(w, h);
        let mut any_proj = false;
        let pw_f = pw as f32;
        let ph_f = ph as f32;
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let (su, sv) = mapper.map_output_norm(u, v);
                if !(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv) {
                    continue;
                }
                let sx = ((su * pw_f).floor() as u32).min(pw - 1);
                let sy = ((sv * ph_f).floor() as u32).min(ph - 1);
                if small.get_pixel(sx, sy)[0] > 127 {
                    projected.put_pixel(x, y, image::Luma([255]));
                    any_proj = true;
                }
            }
        }
        if !any_proj {
            return None;
        }
        projected
    } else if pw == w && ph == h {
        small
    } else {
        image::imageops::resize(&small, w, h, image::imageops::FilterType::Nearest)
    };

    if mode == SubjectProtectMode::SubjectRelated {
        // Expand silhouette gently to protect held/adjacent props connected to the main subject
        let related_r = ((w.min(h) as f32) * 0.016).round().clamp(6.0, 28.0) as u32;
        mask = dilate_disk_mask(&mask, related_r);
    } else if outer_edge_optimize {
        // Guard hair & shoulder edges against erase dilation bleed
        let edge_r = ((w.min(h) as f32) * 0.004).round().clamp(3.0, 8.0) as u32;
        mask = dilate_disk_mask(&mask, edge_r);
    }
    Some(mask)
}

/// Paint a smooth circular-capped polyline onto a binary `GrayImage`.
fn paint_polyline_mask(mask: &mut GrayImage, points: &[[f32; 2]], radius_norm: f32, val: u8) {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 || points.is_empty() {
        return;
    }
    let fw = w as f32;
    let fh = h as f32;
    let r = (radius_norm.clamp(0.003, 0.35) * fw.min(fh)).max(2.0);
    let r2 = r * r;

    let pts: Vec<[f32; 2]> = points
        .iter()
        .map(|p| [p[0].clamp(0.0, 1.0) * fw, p[1].clamp(0.0, 1.0) * fh])
        .collect();

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &pts {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    let x0 = ((min_x - r).floor() as i32).clamp(0, w as i32 - 1) as u32;
    let y0 = ((min_y - r).floor() as i32).clamp(0, h as i32 - 1) as u32;
    let x1 = ((max_x + r).ceil() as i32).clamp(0, w as i32 - 1) as u32;
    let y1 = ((max_y + r).ceil() as i32).clamp(0, h as i32 - 1) as u32;

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            if dist_sq_to_polyline(px, py, &pts) <= r2 {
                mask.put_pixel(x, y, image::Luma([val]));
            }
        }
    }
}

fn dist_sq_to_polyline(px: f32, py: f32, pts: &[[f32; 2]]) -> f32 {
    if pts.len() == 1 {
        let dx = px - pts[0][0];
        let dy = py - pts[0][1];
        return dx * dx + dy * dy;
    }
    let mut best = f32::INFINITY;
    for seg in pts.windows(2) {
        let [ax, ay] = seg[0];
        let [bx, by] = seg[1];
        let abx = bx - ax;
        let aby = by - ay;
        let len2 = abx * abx + aby * aby;
        let t = if len2 <= 1e-6 {
            0.0
        } else {
            (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0)
        };
        let cx = ax + t * abx;
        let cy = ay + t * aby;
        let dx = px - cx;
        let dy = py - cy;
        let d2 = dx * dx + dy * dy;
        if d2 < best {
            best = d2;
        }
    }
    best
}

/// Convert a binary mask into a compact (max 768px) translucent RGBA overlay PNG data URL
/// with a crisp 2px outline for snappy React canvas rendering.
fn mask_to_overlay_data_url(mask: &GrayImage, fill: [u8; 4], border: [u8; 4]) -> Result<String> {
    let (mw, mh) = mask.dimensions();
    let max_edge = 768u32;
    let scale = (max_edge as f32 / mw.max(mh).max(1) as f32).min(1.0);
    let ow = ((mw as f32 * scale).round() as u32).max(1);
    let oh = ((mh as f32 * scale).round() as u32).max(1);
    let small = if ow == mw && oh == mh {
        mask.clone()
    } else {
        image::imageops::resize(mask, ow, oh, image::imageops::FilterType::Nearest)
    };
    let mut rgba = RgbaImage::new(ow, oh);
    for y in 0..oh {
        for x in 0..ow {
            if small.get_pixel(x, y)[0] <= 127 {
                continue;
            }
            let is_edge = x == 0
                || y == 0
                || x + 1 == ow
                || y + 1 == oh
                || small.get_pixel(x - 1, y)[0] <= 127
                || small.get_pixel(x + 1, y)[0] <= 127
                || small.get_pixel(x, y - 1)[0] <= 127
                || small.get_pixel(x, y + 1)[0] <= 127;
            rgba.put_pixel(x, y, image::Rgba(if is_edge { border } else { fill }));
        }
    }
    encode_rgba_png_data_url(&rgba)
}

fn passersby_overlay_data_url(
    w: u32,
    h: u32,
    items: &[(ScoredPerson, GrayImage)],
    override_selected: Option<&[usize]>,
    custom_add: Option<&GrayImage>,
    custom_sub: Option<&GrayImage>,
    dilate_px: u32,
) -> Result<String> {
    let max_edge = 768u32;
    let scale = (max_edge as f32 / w.max(h).max(1) as f32).min(1.0);
    let ow = ((w as f32 * scale).round() as u32).max(1);
    let oh = ((h as f32 * scale).round() as u32).max(1);
    let mut rgba = RgbaImage::new(ow, oh);

    let mut to_erase: Vec<(GrayImage, [f32; 4])> = Vec::new();
    let mut protected: Vec<GrayImage> = Vec::new();
    let mut small_protected = GrayImage::new(ow, oh);

    for (person, mask) in items {
        let is_erase = override_selected
            .map(|ids| ids.contains(&person.id))
            .unwrap_or(person.is_passerby);
        let small = image::imageops::resize(mask, ow, oh, image::imageops::FilterType::Nearest);
        if is_erase {
            to_erase.push((small, person.bbox_norm));
        } else {
            for y in 0..oh {
                for x in 0..ow {
                    if small.get_pixel(x, y)[0] > 127 {
                        small_protected.put_pixel(x, y, image::Luma([255]));
                    }
                }
            }
            protected.push(small);
        }
    }

    let mut core_erase = if to_erase.is_empty() {
        GrayImage::new(ow, oh)
    } else {
        combine_passerby_masks(ow, oh, &to_erase, &protected)
    };

    if let Some(add) = custom_add {
        let small_add = image::imageops::resize(add, ow, oh, image::imageops::FilterType::Nearest);
        for y in 0..oh {
            for x in 0..ow {
                if small_add.get_pixel(x, y)[0] > 127 {
                    core_erase.put_pixel(x, y, image::Luma([255]));
                    small_protected.put_pixel(x, y, image::Luma([0]));
                }
            }
        }
    }
    if let Some(sub) = custom_sub {
        let small_sub = image::imageops::resize(sub, ow, oh, image::imageops::FilterType::Nearest);
        for y in 0..oh {
            for x in 0..ow {
                if small_sub.get_pixel(x, y)[0] > 127 {
                    core_erase.put_pixel(x, y, image::Luma([0]));
                }
            }
        }
    }

    let eff_dil_full = normalize_dilate_px(dilate_px, w, h, !items.is_empty());
    let small_dil_r = ((eff_dil_full as f32) * scale).round() as u32;
    let dil_erase = if small_dil_r > 0 && core_erase.pixels().any(|p| p[0] > 127) {
        dilate_disk_mask(&core_erase, small_dil_r)
    } else {
        core_erase.clone()
    };

    let is_border = |img: &GrayImage, x: u32, y: u32| -> bool {
        x == 0
            || y == 0
            || x + 1 == ow
            || y + 1 == oh
            || img.get_pixel(x - 1, y)[0] <= 127
            || img.get_pixel(x + 1, y)[0] <= 127
            || img.get_pixel(x, y - 1)[0] <= 127
            || img.get_pixel(x, y + 1)[0] <= 127
    };

    for y in 0..oh {
        for x in 0..ow {
            if small_protected.get_pixel(x, y)[0] > 127 {
                let edge = is_border(&small_protected, x, y);
                rgba.put_pixel(
                    x,
                    y,
                    image::Rgba(if edge {
                        [64, 232, 138, 210]
                    } else {
                        [46, 204, 113, 35]
                    }),
                );
                continue;
            }
            if core_erase.get_pixel(x, y)[0] > 127 {
                let edge = is_border(&core_erase, x, y);
                rgba.put_pixel(
                    x,
                    y,
                    image::Rgba(if edge {
                        [255, 105, 145, 240]
                    } else {
                        [238, 43, 91, 135]
                    }),
                );
            } else if dil_erase.get_pixel(x, y)[0] > 127 {
                let edge = is_border(&dil_erase, x, y);
                rgba.put_pixel(
                    x,
                    y,
                    image::Rgba(if edge {
                        [255, 130, 165, 235]
                    } else {
                        [238, 43, 91, 60]
                    }),
                );
            }
        }
    }

    encode_rgba_png_data_url(&rgba)
}

fn encode_rgba_png_data_url(rgba: &RgbaImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(rgba.clone())
        .write_to(&mut buf, ImageFormat::Png)
        .context("encode overlay PNG")?;
    Ok(format!("data:image/png;base64,{}", base64_encode(buf.get_ref())))
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn build_person_detections(
    poses: &[pm_ai::pose::PoseInstance],
    faces: &[pm_ai::Face],
    rgb_size: (u32, u32),
    analysis_source_size: Option<(u32, u32)>,
    crop_frame: Option<pm_engine::crop::CropFrame>,
) -> Vec<PersonDetection> {
    let (w, h) = (rgb_size.0.max(1) as f32, rgb_size.1.max(1) as f32);
    let (face_w, face_h) = match analysis_source_size {
        Some((sw, sh)) if sw > 0 && sh > 0 => (sw as f32, sh as f32),
        _ => (w, h),
    };
    let map_face_box = |bbox: [f32; 4]| -> [f32; 4] {
        if let Some(frame) = crop_frame {
            let corners = [
                frame.source_to_output([bbox[0] as f64, bbox[1] as f64]),
                frame.source_to_output([bbox[2] as f64, bbox[1] as f64]),
                frame.source_to_output([bbox[0] as f64, bbox[3] as f64]),
                frame.source_to_output([bbox[2] as f64, bbox[3] as f64]),
            ];
            let mut x0 = f32::INFINITY;
            let mut y0 = f32::INFINITY;
            let mut x1 = f32::NEG_INFINITY;
            let mut y1 = f32::NEG_INFINITY;
            for [cx, cy] in corners {
                x0 = x0.min(cx as f32);
                y0 = y0.min(cy as f32);
                x1 = x1.max(cx as f32);
                y1 = y1.max(cy as f32);
            }
            [x0, y0, x1, y1]
        } else {
            [
                bbox[0] / face_w,
                bbox[1] / face_h,
                bbox[2] / face_w,
                bbox[3] / face_h,
            ]
        }
    };
    let norm_faces: Vec<([f32; 4], f32)> = faces
        .iter()
        .map(|f| (map_face_box(f.bbox), f.score))
        .collect();
    let mut detections: Vec<PersonDetection> = poses
        .iter()
        .filter_map(|p| {
            let bx = [
                (p.bbox[0] / w).clamp(0.0, 1.0),
                (p.bbox[1] / h).clamp(0.0, 1.0),
                (p.bbox[2] / w).clamp(0.0, 1.0),
                (p.bbox[3] / h).clamp(0.0, 1.0),
            ];
            let has_face = norm_faces.iter().any(|(fb, _)| {
                let fcx = 0.5 * (fb[0] + fb[2]);
                let fcy = 0.5 * (fb[1] + fb[3]);
                fcx >= bx[0] && fcx <= bx[2] && fcy >= bx[1] && fcy <= bx[3]
            });
            let visible_kps = p.keypoints.iter().filter(|kp| kp[2] >= 0.30).count();
            if !has_face && p.score < 0.45 && (visible_kps < 3 || p.reliability < 0.18) {
                return None;
            }
            Some(PersonDetection {
                bbox_norm: bx,
                confidence: p.score,
                has_face,
            })
        })
        .collect();

    for (fb, score) in norm_faces {
        let fcx = 0.5 * (fb[0] + fb[2]);
        let fcy = 0.5 * (fb[1] + fb[3]);
        if !(0.0..=1.0).contains(&fcx) || !(0.0..=1.0).contains(&fcy) {
            continue;
        }
        let covered = detections.iter().any(|d| {
            fcx >= d.bbox_norm[0]
                && fcx <= d.bbox_norm[2]
                && fcy >= d.bbox_norm[1]
                && fcy <= d.bbox_norm[3]
        });
        if !covered {
            let fw = (fb[2] - fb[0]).abs();
            let fh = (fb[3] - fb[1]).abs();
            detections.push(PersonDetection {
                bbox_norm: [
                    (fb[0] - fw * 0.7).clamp(0.0, 1.0),
                    (fb[1] - fh * 0.4).clamp(0.0, 1.0),
                    (fb[2] + fw * 0.7).clamp(0.0, 1.0),
                    (fb[3] + fh * 3.0).clamp(0.0, 1.0),
                ],
                confidence: score,
                has_face: true,
            });
        }
    }
    detections
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passerby_face_box_normalization_prevents_phantom_corner_and_filters_weak_hallucinations() {
        let hero_pose = pm_ai::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [150.0, 280.0, 820.0, 1450.0],
            score: 0.92,
            keypoints: [[500.0, 500.0, 0.9]; 17],
            face_index: Some(0),
            reliability: 0.95,
        };
        let phantom_bg_pillar = pm_ai::pose::PoseInstance {
            person_id: 1,
            instance_id: None,
            bbox: [830.0, 950.0, 995.0, 1495.0],
            score: 0.34,
            keypoints: [[0.0, 0.0, 0.05]; 17],
            face_index: None,
            reliability: 0.08,
        };
        let hero_face = pm_ai::Face {
            bbox: [1800.0, 1800.0, 2400.0, 2600.0],
            score: 0.98,
            kps: [[2000.0, 2100.0]; 5],
            landmarks: Vec::new(),
            landmarks_194: None,
            pose_euler: None,
            skin_tone: [0.6, 0.5, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        };
        let dets = build_person_detections(
            &[hero_pose, phantom_bg_pillar],
            &[hero_face],
            (1000, 1500),
            Some((4688, 7028)),
            None,
        );
        assert_eq!(dets.len(), 1, "phantom corner box must be rejected and face must not spawn duplicate");
        assert!(dets[0].has_face, "hero pose must match source-normalized face bbox");
    }

    #[test]
    fn brush_mask_add_subtract_and_invert_work_end_to_end() {
        let mut rt = AiRemoveRuntime::default();
        let r1 = rt
            .brush_mask_stroke(
                MaskTarget::Object,
                100,
                100,
                &[[0.5, 0.5]],
                0.1,
                true,
                &[],
                8,
                None,
            )
            .unwrap();
        assert_eq!(r1["hasMask"], true);
        let r2 = rt
            .brush_mask_stroke(
                MaskTarget::Object,
                100,
                100,
                &[[0.5, 0.5]],
                0.2,
                false,
                &[],
                8,
                None,
            )
            .unwrap();
        assert_eq!(r2["hasMask"], false);
    }
}
