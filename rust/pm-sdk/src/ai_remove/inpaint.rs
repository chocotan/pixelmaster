//! Lazy ONNX session loading (SAM 2, LaMa, YOLOv8n-Pose, Depth Anything V2)
//! and object / passerby segmentation & inpaint execution.

use std::path::Path;

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage};
use pm_ai::{
    depth::DepthEstimator,
    inpaint::{fast_inpaint_adaptive, AdaptivePatch, InpaintEngine, InpaintOptions, LamaInpaint},
    model_paths::ModelCatalogSnapshot,
    passerby::classify_passersby,
    pose::PoseEstimator,
    sam2::{Sam2Point, Sam2Segmenter},
    AIContext,
};

use crate::repair::AiInpaintPatch;

use super::blend::passersby_overlay_data_url;
use super::crop::build_person_detections;
use super::mask::mask_has_active_pixels;
use super::{AiRemoveRuntime, MaskTarget};

const DEFAULT_DILATE_PX: u32 = 14;
const MAX_PASSERBY_DETECTIONS: usize = 24;
const PASSERBY_POSE_CONF_THRESHOLD: f32 = 0.30;
const PASSERBY_SAM2_PROMPT_Y_RATIO: f32 = 0.42;

impl AiRemoveRuntime {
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
        let verified = ModelCatalogSnapshot::capture_runtime()?
            .verified_runtime_binding(models_dir, "lama_inpaint")?;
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
            dilate_px: dilate_px.unwrap_or(DEFAULT_DILATE_PX),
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
        Ok(convert_adaptive_patches(adaptive))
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
        let poses = PoseEstimator::new(&pose_binding.path.to_string_lossy())?.detect_with_limit(
            rgb,
            MAX_PASSERBY_DETECTIONS,
            PASSERBY_POSE_CONF_THRESHOLD,
        )?;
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
                y: b[1] + PASSERBY_SAM2_PROMPT_Y_RATIO * (b[3] - b[1]),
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
            DEFAULT_DILATE_PX,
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
            mask_has_active_pixels(&combined_erase),
            "请先点击「智能识别」或使用「编辑选区」涂抹需要祛除的路人"
        );

        let combined_protect = self.build_passerby_protect_mask(w, h, selected_ids);
        let opts = InpaintOptions {
            dilate_px: dilate_px.unwrap_or(DEFAULT_DILATE_PX),
            feather_px,
            from_sam2: !self.last_passersby.is_empty(),
            engine: InpaintEngine::Deep,
        };
        let lama = Self::ensure_lama(&mut self.lama, &mut self.lama_binding, models_dir)?;
        let adaptive = lama.inpaint_adaptive_with_options(
            rgb,
            &combined_erase,
            combined_protect.as_ref(),
            opts,
        )?;
        self.sam2_emb = None;
        self.last_passersby.clear();
        self.passerby_custom_add = None;
        self.passerby_custom_sub = None;
        Ok(convert_adaptive_patches(adaptive))
    }
}

fn convert_adaptive_patches(adaptive: Vec<AdaptivePatch>) -> Vec<AiInpaintPatch> {
    adaptive
        .into_iter()
        .map(|p| AiInpaintPatch {
            rect_norm: p.rect_norm,
            width: p.rgba.width(),
            height: p.rgba.height(),
            rgba: p.rgba.into_raw(),
            base_alpha: None,
            cached_png_b64: None,
        })
        .collect()
}
