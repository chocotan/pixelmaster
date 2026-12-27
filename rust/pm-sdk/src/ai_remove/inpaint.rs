//! Lazy ONNX session loading (SAM 2, LaMa, Depth Anything V2 + pooled D-FINE-S)
//! and object / passerby segmentation & inpaint execution with cancellation and HD local ROI support.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage};
use pm_ai::{
    depth::DepthEstimator,
    inpaint::{
        dilate_disk_mask, fast_inpaint_adaptive_with_refiner, normalize_dilate_px, AdaptivePatch,
        InpaintEngine, InpaintOptions, LamaInpaint,
    },
    matting_refine::{
        refine_gray_auto_with_config, MattingRefineConfig, MattingRefiner,
        MODEL_FILENAME as MATTING_REFINE_FILENAME,
    },
    model_paths::ModelCatalogSnapshot,
    passerby::{bokeh_blur_factor, classify_passersby_with_faces, ScoredPerson},
    person_detector::{PersonDetector, MAX_DETECTIONS},
    sam2::{Sam2Point, Sam2Segmenter},
    AIContext,
};

use crate::repair::AiInpaintPatch;
use crate::runtime::analysis_models::SharedAnalysisModels;

use super::blend::passersby_overlay_data_url;
use super::crop::{
    build_person_detections_from_norm_faces, project_faces_with_mapper, resize_mask_bilinear,
};
use super::mask::{
    apply_binary_mask_override, fuse_subject_semantics, mask_has_active_pixels,
    remove_nested_detections, supplement_detections_from_semantic_mask, MASK_BINARY_THRESHOLD,
    MASK_ON,
};
use super::{AiRemoveRuntime, MaskTarget};

pub(crate) const DEFAULT_DILATE_PX: u32 = 14;
const PASSERBY_SAM2_PROMPT_Y_RATIO: f32 = 0.42;
const MAX_HD_ROIS_PER_ERASE: usize = 8;

/// Pre-rendered high-resolution local ROI crop for an adaptive inpaint component.
pub struct PreRenderedHdRoi {
    pub rect_norm: [f32; 4],
    pub rgb: RgbImage,
}

impl AiRemoveRuntime {
    fn ensure_sam2(&mut self, models_dir: &Path) -> Result<&mut Sam2Segmenter> {
        let catalog = ModelCatalogSnapshot::capture_runtime()?;
        let enc = catalog.verified_runtime_binding(models_dir, "sam2_encoder")?;
        let dec = catalog.verified_runtime_binding(models_dir, "sam2_decoder")?;
        let key = (enc.artifact_digest, dec.artifact_digest);
        if self.sam2.is_none() || self.sam2_binding != Some(key) {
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

    fn ensure_depth(&mut self, models_dir: &Path) -> Result<Option<(&mut DepthEstimator, String)>> {
        let catalog = ModelCatalogSnapshot::capture_runtime()?;
        let Ok(binding) = catalog.verified_runtime_binding(models_dir, "depth_anything_v2") else {
            return Ok(None);
        };
        if self.depth.is_none() || self.depth_binding != Some(binding.artifact_digest) {
            self.depth = None;
            self.depth_binding = None;
            self.depth = Some(DepthEstimator::new(&binding.path.to_string_lossy())?);
            self.depth_binding = Some(binding.artifact_digest);
        }
        let manifest_id = binding.manifest_id;
        Ok(self.depth.as_mut().map(|d| (d, manifest_id)))
    }

    fn ensure_lama(&mut self, models_dir: &Path) -> Result<&mut LamaInpaint> {
        // Stage-wise VRAM mutual exclusion: release Depth before loading heavy Big-LaMa.
        self.depth = None;
        self.depth_binding = None;
        let verified = ModelCatalogSnapshot::capture_runtime()?
            .verified_runtime_binding(models_dir, "inpaint_lama")?;
        if self.lama.is_none() || self.lama_binding != Some(verified.artifact_digest) {
            self.lama = None;
            self.lama_binding = None;
            self.lama = Some(LamaInpaint::new(&verified.path.to_string_lossy())?);
            self.lama_binding = Some(verified.artifact_digest);
        }
        self.lama.as_mut().context("LaMa inpaint unavailable")
    }

    /// Lazily load or reload the optional neural boundary matting refiner
    /// (`models/custom/matting_refine.onnx`), returning `None` cleanly when absent.
    fn ensure_matting_refine(&mut self, models_dir: &Path) -> Option<&mut MattingRefiner> {
        let custom_path = models_dir.join("custom").join(MATTING_REFINE_FILENAME);
        let root_path = models_dir.join(MATTING_REFINE_FILENAME);
        let found = if custom_path.is_file() {
            Some(custom_path)
        } else if root_path.is_file() {
            Some(root_path)
        } else {
            None
        };
        let Some(path) = found else {
            self.matting_refine = None;
            self.matting_refine_key = None;
            return None;
        };
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        let key = (path, mtime);
        if self.matting_refine.is_none() || self.matting_refine_key.as_ref() != Some(&key) {
            self.matting_refine = MattingRefiner::try_load_from_models_dir(models_dir);
            self.matting_refine_key = if self.matting_refine.is_some() {
                Some(key)
            } else {
                None
            };
        }
        self.matting_refine.as_mut()
    }

    /// Refine a subject/hero protection mask using the neural `MattingRefiner` when deployed,
    /// falling back automatically to an interior-preserving RGB Guided Filter when absent.
    fn refine_protect_mask(
        &mut self,
        models_dir: &Path,
        rgb: &RgbImage,
        coarse: &GrayImage,
        fallback_radius: usize,
    ) -> GrayImage {
        let cfg = MattingRefineConfig {
            fallback_radius,
            fallback_eps: 1.0e-3,
            ..MattingRefineConfig::default()
        };
        let refiner = self.ensure_matting_refine(models_dir);
        let (mut refined, stats) = refine_gray_auto_with_config(refiner, rgb, coarse, &cfg);
        let tail_thresh = if stats.used_neural { 16u8 } else { 28u8 };
        for p in refined.as_mut() {
            if *p < tail_thresh {
                *p = 0;
            }
        }
        // When using the RGB Guided Filter fallback, prevent dark garments near dark backgrounds
        // from being softened deep inside the solid coarse hero interior.
        if !stats.used_neural {
            let aligned_coarse: std::borrow::Cow<'_, GrayImage> =
                if coarse.dimensions() == rgb.dimensions() {
                    std::borrow::Cow::Borrowed(coarse)
                } else {
                    std::borrow::Cow::Owned(resize_mask_bilinear(coarse, rgb.width(), rgb.height()))
                };
            preserve_guided_hero_interior(&mut refined, &aligned_coarse, (fallback_radius + 1) as u32);
        }
        refined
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
        if self
            .sam2_emb
            .as_ref()
            .is_some_and(|e| e.source_width == rgb.width() && e.source_height == rgb.height())
        {
            return Ok(());
        }
        let sam2 = self.sam2.as_mut().context("SAM2 segmenter unavailable")?;
        let emb = sam2.encode(rgb)?;
        self.sam2_emb = Some(emb);
        Ok(())
    }

    /// Compute normalized 2.5x context ROI rectangles for the currently active mask so the
    /// caller can pre-render 1:1 HD crops (capped at 1024px) during short-lock preparation.
    pub(crate) fn plan_hd_roi_rects(
        &self,
        target: MaskTarget,
        w: u32,
        h: u32,
        selected_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Vec<[f32; 4]> {
        let raw_mask = match target {
            MaskTarget::Object => match self.last_object_mask.as_ref() {
                Some(m) => resize_mask_bilinear(m, w, h),
                None => return Vec::new(),
            },
            MaskTarget::Passerby => self.compose_passerby_raw_mask(w, h, selected_ids),
        };
        let from_sam2 = match target {
            MaskTarget::Object => self.object_mask_from_sam2,
            MaskTarget::Passerby => self
                .last_passersby
                .iter()
                .any(|(p, _)| selected_ids.contains(&p.id)),
        };
        let eff_dil = normalize_dilate_px(dilate_px, w, h, from_sam2);
        let mut work = if eff_dil > 0 {
            dilate_disk_mask(&raw_mask, eff_dil)
        } else {
            raw_mask
        };
        // Only exclude solid deep hero interior when planning HD ROI boxes so touching rims stay
        // fully inside the planned HD crop window.
        if let Some(pm) = protect_mask {
            let aligned = resize_mask_bilinear(pm, w, h);
            for y in 0..h {
                for x in 0..w {
                    if aligned.get_pixel(x, y)[0] >= 245 {
                        work.put_pixel(x, y, image::Luma([0]));
                    }
                }
            }
        }
        let boxes = coarse_mask_boxes(&work, 8);
        let mut rects = Vec::new();
        for [bx0, by0, bx1, by1] in boxes.into_iter().take(MAX_HD_ROIS_PER_ERASE) {
            let bw = (bx1 - bx0).max(1);
            let bh = (by1 - by0).max(1);
            let ctx_w = ((bw as f32 * 2.5).round() as u32).max(320).min(w);
            let ctx_h = ((bh as f32 * 2.5).round() as u32).max(320).min(h);
            let ctx_w = ctx_w.max((ctx_h as f32 / 2.2) as u32).min(w);
            let ctx_h = ctx_h.max((ctx_w as f32 / 2.2) as u32).min(h);
            // Only worth rendering HD when the base ROI is smaller than the 1024px HD ceiling.
            if ctx_w.max(ctx_h) >= 960 {
                continue;
            }
            let cx = (bx0 + bx1) / 2;
            let cy = (by0 + by1) / 2;
            let mut rx0 = cx.saturating_sub(ctx_w / 2);
            let mut ry0 = cy.saturating_sub(ctx_h / 2);
            if rx0 + ctx_w > w {
                rx0 = w.saturating_sub(ctx_w);
            }
            if ry0 + ctx_h > h {
                ry0 = h.saturating_sub(ctx_h);
            }
            let rw = ctx_w.min(w - rx0);
            let rh = ctx_h.min(h - ry0);
            rects.push([
                rx0 as f32 / w as f32,
                ry0 as f32 / h as f32,
                (rx0 + rw) as f32 / w as f32,
                (ry0 + rh) as f32 / h as f32,
            ]);
        }
        rects
    }

    /// Raw (zero Base64) interactive SAM 2 segmentation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn segment_object_raw(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
        additive: bool,
        check_cancel: &dyn Fn() -> Result<()>,
    ) -> Result<(Option<image::RgbaImage>, [f32; 4], f32, f32)> {
        check_cancel()?;
        self.ensure_embeddings(models_dir, photo_path, repair_rev, rgb)?;
        check_cancel()?;
        let (w, h) = rgb.dimensions();
        let emb = self.sam2_emb.as_ref().context("missing SAM2 embeddings")?;
        let sam2 = self.sam2.as_mut().context("SAM2 segmenter unavailable")?;
        let res = sam2.segment_with_guide(
            emb,
            rgb,
            points,
            box_norm,
            Sam2Segmenter::DEFAULT_LOGIT_THRESH,
        )?;
        let coverage = if additive {
            if let Some(mut prev) = self.last_object_mask.take() {
                if prev.dimensions() != (w, h) {
                    prev = resize_mask_bilinear(&prev, w, h);
                }
                apply_binary_mask_override(&mut prev, &res.mask, MASK_ON);
                let active = prev
                    .pixels()
                    .filter(|p| p[0] > MASK_BINARY_THRESHOLD)
                    .count();
                let cov = active as f32 / (w.max(1) as f32 * h.max(1) as f32);
                self.last_object_mask = Some(prev);
                cov
            } else {
                self.last_object_mask = Some(res.mask);
                res.coverage
            }
        } else {
            self.last_object_mask = Some(res.mask);
            res.coverage
        };
        self.object_mask_from_sam2 = true;
        let overlay = self.render_object_wysiwyg_rgba(w, h, dilate_px, protect_mask);
        Ok((overlay, res.bbox_norm, res.iou, coverage))
    }

    /// Interactive point/box SAM 2 segmentation -> returns WYSIWYG dilated + subject-protected overlay.
    #[allow(clippy::too_many_arguments)]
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
        additive: bool,
    ) -> Result<serde_json::Value> {
        let (_, bbox, iou, coverage) = self.segment_object_raw(
            models_dir,
            photo_path,
            repair_rev,
            rgb,
            points,
            box_norm,
            dilate_px,
            protect_mask,
            additive,
            &|| Ok(()),
        )?;
        let overlay =
            self.render_object_wysiwyg_overlay(rgb.width(), rgb.height(), dilate_px, protect_mask)?;
        Ok(serde_json::json!({
            "overlayDataUrl": overlay,
            "bbox": bbox,
            "iou": iou,
            "coverage": coverage,
            "hasMask": coverage > 0.0,
        }))
    }

    /// Returns `true` when the active object erase mask touches `person_mask` without targeting
    /// the person (`overlap < 30%` of erase and `< 20%` of person), enabling automatic Seam Shield.
    pub(crate) fn object_mask_touches_non_target_person(&self, person_mask: &GrayImage) -> bool {
        let Some(raw_mask) = self.last_object_mask.as_ref() else {
            return false;
        };
        let (w, h) = person_mask.dimensions();
        if w == 0 || h == 0 {
            return false;
        }
        let erase = resize_mask_bilinear(raw_mask, w, h);
        let mut erase_area = 0usize;
        let mut person_area = 0usize;
        let mut overlap = 0usize;
        for y in 0..h {
            for x in 0..w {
                let e = erase.get_pixel(x, y)[0] > 127;
                let p = person_mask.get_pixel(x, y)[0] > 127;
                erase_area += usize::from(e);
                person_area += usize::from(p);
                overlap += usize::from(e && p);
            }
        }
        if erase_area == 0 || person_area == 0 {
            return false;
        }
        if overlap * 100 >= erase_area * 30 || overlap * 100 >= person_area * 20 {
            return false;
        }
        let near = dilate_disk_mask(&erase, 12);
        for y in 0..h {
            for x in 0..w {
                if near.get_pixel(x, y)[0] > 127 && person_mask.get_pixel(x, y)[0] > 127 {
                    return true;
                }
            }
        }
        false
    }

    /// Erase the currently segmented/brushed object mask using Deep AI (LaMa-512) or Fast Harmonic engine.
    pub fn erase_object_ex(
        &mut self,
        models_dir: &Path,
        rgb: &RgbImage,
        protect_mask: Option<&GrayImage>,
        dilate_px: Option<u32>,
        feather_px: Option<u32>,
        engine: InpaintEngine,
        source_crop: Option<pm_engine::crop::CropSettings>,
        hd_rois: &[PreRenderedHdRoi],
        check_cancel: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<AiInpaintPatch>> {
        check_cancel()?;
        let raw_mask = self
            .last_object_mask
            .as_ref()
            .context("请先点选、框选或涂抹需要消除的杂物")?;
        let (w, h) = rgb.dimensions();
        let aligned_mask = resize_mask_bilinear(raw_mask, w, h);
        let gf_r = ((w.max(h) as f32 / 192.0) * 1.1).round().clamp(4.0, 9.0) as usize;
        let aligned_prot = protect_mask.map(|pm| {
            let bilinear = resize_mask_bilinear(pm, w, h);
            self.refine_protect_mask(models_dir, rgb, &bilinear, gf_r)
        });
        let from_sam2 = self.object_mask_from_sam2;
        let opts = InpaintOptions {
            dilate_px: dilate_px.unwrap_or(DEFAULT_DILATE_PX),
            feather_px,
            from_sam2,
            engine,
        };
        let adaptive = if engine == InpaintEngine::Fast {
            let _ = self.ensure_matting_refine(models_dir);
            fast_inpaint_adaptive_with_refiner(
                rgb,
                &aligned_mask,
                aligned_prot.as_ref(),
                opts,
                self.matting_refine.as_mut(),
                check_cancel,
            )?
        } else {
            let _ = self.ensure_lama(models_dir)?;
            let _ = self.ensure_matting_refine(models_dir);
            let lama = self.lama.as_mut().context("LaMa inpaint unavailable")?;
            let matting = self.matting_refine.as_mut();
            if hd_rois.is_empty() {
                lama.inpaint_adaptive_with_refiner(
                    rgb,
                    &aligned_mask,
                    aligned_prot.as_ref(),
                    opts,
                    matting,
                    check_cancel,
                )?
            } else {
                lama.inpaint_adaptive_hd_with_refiner(
                    rgb,
                    &aligned_mask,
                    aligned_prot.as_ref(),
                    opts,
                    matting,
                    |rect_norm, _, _| Ok(match_pre_rendered_hd_roi(hd_rois, rect_norm)),
                    check_cancel,
                )?
            }
        };
        self.last_object_mask = None;
        self.object_mask_from_sam2 = false;
        self.sam2_emb = None; // background changed; next click re-encodes fresh pixels
        Ok(convert_adaptive_patches(adaptive, source_crop))
    }

    /// Raw (zero Base64) passerby detection using shared pooled D-FINE-S, cached Depth Anything V2,
    /// semantic supplementation for missed distant/back-facing people, and SAM 2 mutual-inhibition
    /// negative prompts so neighboring hero subjects aren't clipped.
    pub(super) fn detect_passersby_raw(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
        shared_models: Option<Arc<SharedAnalysisModels>>,
        norm_faces: &[([f32; 4], f32)],
        semantic_person_mask: Option<&GrayImage>,
        dilate_px: u32,
        check_cancel: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<ScoredPerson>, Option<image::RgbaImage>, bool)> {
        check_cancel()?;
        let catalog = ModelCatalogSnapshot::capture_runtime()?;
        let _catalog = catalog.enter();
        let boxes = if let Some(shared) = shared_models {
            shared.detect_persons_shared(rgb)?
        } else {
            let binding = catalog.verified_runtime_binding(models_dir, "person_detector")?;
            PersonDetector::new(&binding.path.to_string_lossy())?.detect_for_removal(rgb)?
        };
        check_cancel()?;
        let mut detections =
            build_person_detections_from_norm_faces(&boxes, norm_faces, rgb.dimensions());
        if let Some(sem) = semantic_person_mask {
            supplement_detections_from_semantic_mask(
                &mut detections,
                sem,
                norm_faces,
                MAX_DETECTIONS,
            );
        }

        let mut depth_manifest = None;
        let mut depth_error = None;
        let depth_map = match self.ensure_depth(models_dir) {
            Ok(Some((estimator, mid))) => {
                depth_manifest = Some(mid);
                match estimator.estimate(rgb) {
                    Ok(map) => Some(map),
                    Err(error) => {
                        depth_error = Some(format!("{error:#}"));
                        None
                    }
                }
            }
            Ok(None) => None,
            Err(error) => {
                depth_error = Some(format!("{error:#}"));
                None
            }
        };
        check_cancel()?;
        // A second box on the same subject would become a negative prompt on its own clothes.
        remove_nested_detections(&mut detections, norm_faces, depth_map.as_ref(), Some(rgb));
        let det_confs: Vec<([f32; 4], f32)> = detections
            .iter()
            .map(|d| (d.bbox_norm, d.confidence))
            .collect();
        let depth_used = depth_map.is_some();
        pm_ai::portrait_trace::event("passerby_detect", || {
            serde_json::json!({
                "detections": detections.len(),
                "depth_used": depth_used,
                "depth_manifest": depth_manifest,
                "depth_error": depth_error,
            })
        });
        let scored =
            classify_passersby_with_faces(rgb, &detections, depth_map.as_ref(), norm_faces);

        if scored.is_empty() {
            self.last_passersby.clear();
            self.clear_target_mask(MaskTarget::Passerby);
            return Ok((Vec::new(), None, depth_used));
        }

        self.ensure_embeddings(models_dir, photo_path, repair_rev, rgb)?;
        check_cancel()?;

        let primary = norm_faces
            .first()
            .and_then(|f| {
                scored
                    .iter()
                    .filter(|p| !p.is_passerby && super::mask::covers_face(p.bbox_norm, f.0))
                    .max_by(|a, b| a.subject_score.total_cmp(&b.subject_score))
            })
            .map(|p| p.id);
        let mut results = Vec::with_capacity(scored.len());
        for person in &scored {
            check_cancel()?;
            let b = person.bbox_norm;
            let mut prompts = vec![Sam2Point {
                x: 0.5 * (b[0] + b[2]),
                y: b[1] + PASSERBY_SAM2_PROMPT_Y_RATIO * (b[3] - b[1]),
                positive: true,
            }];
            // Mutual-inhibition negative prompts: suppress neighboring people (especially adjacent
            // hero subjects) when boxes overlap or sit closely side-by-side.
            let pad_x = (b[2] - b[0]).max(0.04) * 0.35;
            let pad_y = (b[3] - b[1]).max(0.04) * 0.25;
            let mut neg_added = 0usize;
            // Spend the four prompts on the erase/protect boundary before other neighbors.
            let neighbors = scored
                .iter()
                .filter(|p| p.is_passerby != person.is_passerby)
                .chain(
                    scored
                        .iter()
                        .filter(|p| p.is_passerby == person.is_passerby),
                );
            for other in neighbors {
                if neg_added >= 4 {
                    break;
                }
                if other.id == person.id {
                    continue;
                }
                let ob = other.bbox_norm;
                let near_x = ob[0] <= b[2] + pad_x && ob[2] >= b[0] - pad_x;
                let near_y = ob[1] <= b[3] + pad_y && ob[3] >= b[1] - pad_y;
                if !near_x || !near_y {
                    continue;
                }
                let ox = 0.5 * (ob[0] + ob[2]);
                let oy = ob[1] + PASSERBY_SAM2_PROMPT_Y_RATIO * (ob[3] - ob[1]);
                // Do not place a negative point directly on top of this person's own positive center
                let dist2 = (ox - prompts[0].x).powi(2) + (oy - prompts[0].y).powi(2);
                if dist2 > 0.0004 {
                    prompts.push(Sam2Point {
                        x: ox,
                        y: oy,
                        positive: false,
                    });
                    neg_added += 1;
                }
            }
            let emb = self.sam2_emb.as_ref().context("missing SAM2 embeddings")?;
            let sam2 = self.sam2.as_mut().context("SAM2 segmenter unavailable")?;
            let blur_t = bokeh_blur_factor(person.sharpness_score);
            let logit_thresh = if person.is_passerby {
                Sam2Segmenter::DEFAULT_LOGIT_THRESH - 0.85 * blur_t
            } else {
                Sam2Segmenter::DEFAULT_LOGIT_THRESH
            };
            let gf_eps = if person.is_passerby {
                1.5e-3 + 3.5e-3 * blur_t
            } else {
                1.2e-3
            };
            let mut seg = sam2.segment_with_guide_eps(
                emb,
                rgb,
                &prompts,
                Some(b),
                logit_thresh,
                gf_eps,
            )?;
            if let Some(semantic) = semantic_person_mask.filter(|_| !person.is_passerby) {
                fuse_subject_semantics(
                    &mut seg.mask,
                    semantic,
                    person,
                    depth_map.as_ref(),
                    &scored,
                    primary == Some(person.id),
                );
                let gf_r = ((rgb.width().max(rgb.height()) as f32 / 256.0) * 1.1)
                    .round()
                    .clamp(4.0, 8.0) as usize;
                seg.mask = self.refine_protect_mask(models_dir, rgb, &seg.mask, gf_r);
            }
            results.push((person.clone(), seg.mask));
        }

        // Hero-costume false-passerby cleanup: drop low-confidence (< 0.35), faceless passersby
        // sitting near hero depth whose mask overlaps the protected hero silhouette >= 55%.
        let (rw, rh) = rgb.dimensions();
        let mut hero_union = GrayImage::new(rw, rh);
        let mut has_hero = false;
        let mut hero_max_depth = 0.0f32;
        for (p, m) in &results {
            if !p.is_passerby {
                has_hero = true;
                hero_max_depth = hero_max_depth.max(p.depth_score);
                apply_binary_mask_override(&mut hero_union, m, MASK_ON);
            }
        }
        if has_hero {
            results.retain(|(p, m)| {
                if !p.is_passerby || p.has_face {
                    return true;
                }
                let conf = det_confs
                    .iter()
                    .find(|(bb, _)| {
                        (bb[0] - p.bbox_norm[0]).abs() < 1e-4
                            && (bb[1] - p.bbox_norm[1]).abs() < 1e-4
                            && (bb[2] - p.bbox_norm[2]).abs() < 1e-4
                            && (bb[3] - p.bbox_norm[3]).abs() < 1e-4
                    })
                    .map(|(_, c)| *c)
                    .unwrap_or(1.0);
                if conf >= 0.35 || (depth_used && p.depth_score < 0.78 * hero_max_depth) {
                    return true;
                }
                let mut total = 0u64;
                let mut overlap = 0u64;
                for (mp, hp) in m.pixels().zip(hero_union.pixels()) {
                    if mp[0] > MASK_BINARY_THRESHOLD {
                        total += 1;
                        if hp[0] > MASK_BINARY_THRESHOLD {
                            overlap += 1;
                        }
                    }
                }
                total == 0 || (overlap as f32 / total as f32) < 0.55
            });
            for (idx, (p, _)) in results.iter_mut().enumerate() {
                p.id = idx;
            }
        }

        self.clear_target_mask(MaskTarget::Passerby);
        self.last_passersby = results;
        let init_selected: Vec<usize> = self
            .last_passersby
            .iter()
            .filter(|(p, _)| p.is_passerby)
            .map(|(p, _)| p.id)
            .collect();
        let overlay =
            self.render_passerby_overlay_rgba(rgb.width(), rgb.height(), &init_selected, dilate_px);
        let candidates: Vec<ScoredPerson> =
            self.last_passersby.iter().map(|(p, _)| p.clone()).collect();
        Ok((candidates, overlay, depth_used))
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
        mapper: Option<&crate::masks::OutputToSourceMapper>,
        analysis_source_size: Option<(u32, u32)>,
        crop_frame: Option<pm_engine::crop::CropFrame>,
        shared_models: Option<Arc<SharedAnalysisModels>>,
        semantic_person_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        let faces = ai_ctx.map(|c| c.faces.as_slice()).unwrap_or(&[]);
        let norm_faces = project_faces_with_mapper(
            faces,
            mapper,
            rgb.dimensions(),
            analysis_source_size,
            crop_frame,
        );
        let (candidates, _, depth_used) = self.detect_passersby_raw(
            models_dir,
            photo_path,
            repair_rev,
            rgb,
            shared_models,
            &norm_faces,
            semantic_person_mask,
            DEFAULT_DILATE_PX,
            &|| Ok(()),
        )?;
        if candidates.is_empty() {
            return Ok(serde_json::json!({
                "candidates": [],
                "overlayDataUrl": null,
                "depthUsed": depth_used,
            }));
        }
        let overlay = passersby_overlay_data_url(
            rgb.width(),
            rgb.height(),
            &self.last_passersby,
            None,
            None,
            None,
            DEFAULT_DILATE_PX,
        )?;
        Ok(serde_json::json!({
            "candidates": candidates,
            "overlayDataUrl": overlay,
            "depthUsed": depth_used,
        }))
    }

    /// Erase selected passerby candidates + custom brush edits with foot-shadow extension
    /// while strictly protecting all unselected (main-subject) person masks.
    pub fn erase_passersby_ex(
        &mut self,
        models_dir: &Path,
        rgb: &RgbImage,
        selected_ids: &[usize],
        dilate_px: Option<u32>,
        feather_px: Option<u32>,
        semantic_subject_mask: Option<&GrayImage>,
        source_crop: Option<pm_engine::crop::CropSettings>,
        hd_rois: &[PreRenderedHdRoi],
        check_cancel: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<AiInpaintPatch>> {
        check_cancel()?;
        let (w, h) = rgb.dimensions();
        let combined_erase = self.compose_passerby_raw_mask(w, h, selected_ids);
        anyhow::ensure!(
            mask_has_active_pixels(&combined_erase),
            "请先点击「智能识别」或使用「编辑选区」涂抹需要祛除的路人"
        );

        let raw_protect = self.build_passerby_protect_mask(
            w,
            h,
            selected_ids,
            semantic_subject_mask,
            &combined_erase,
        );
        let combined_protect = raw_protect.map(|pm| {
            let gf_r = ((w.max(h) as f32 / 256.0) * 1.1).round().clamp(4.0, 8.0) as usize;
            let mut refined = self.refine_protect_mask(models_dir, rgb, &pm, gf_r);
            if let Some(sub) = &self.passerby_custom_sub {
                let aligned_sub = resize_mask_bilinear(sub, w, h);
                for y in 0..h {
                    for x in 0..w {
                        if aligned_sub.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                            refined.put_pixel(x, y, image::Luma([MASK_ON]));
                        }
                    }
                }
            }
            refined
        });
        let max_blur_t = self
            .last_passersby
            .iter()
            .filter(|(p, _)| selected_ids.contains(&p.id))
            .map(|(p, _)| bokeh_blur_factor(p.sharpness_score))
            .fold(0.0f32, f32::max);
        let eff_feather_px = if max_blur_t > 0.01 {
            let base_feather = feather_px.unwrap_or(8);
            Some(base_feather.saturating_add((max_blur_t * 6.0).round() as u32))
        } else {
            feather_px
        };
        let opts = InpaintOptions {
            dilate_px: dilate_px.unwrap_or(DEFAULT_DILATE_PX),
            feather_px: eff_feather_px,
            from_sam2: self
                .last_passersby
                .iter()
                .any(|(p, _)| selected_ids.contains(&p.id)),
            engine: InpaintEngine::Deep,
        };
        let _ = self.ensure_lama(models_dir)?;
        let _ = self.ensure_matting_refine(models_dir);
        let lama = self.lama.as_mut().context("LaMa inpaint unavailable")?;
        let matting = self.matting_refine.as_mut();
        let adaptive = if hd_rois.is_empty() {
            lama.inpaint_adaptive_with_refiner(
                rgb,
                &combined_erase,
                combined_protect.as_ref(),
                opts,
                matting,
                check_cancel,
            )?
        } else {
            lama.inpaint_adaptive_hd_with_refiner(
                rgb,
                &combined_erase,
                combined_protect.as_ref(),
                opts,
                matting,
                |rect_norm, _, _| Ok(match_pre_rendered_hd_roi(hd_rois, rect_norm)),
                check_cancel,
            )?
        };
        self.sam2_emb = None;
        self.last_passersby.clear();
        self.passerby_custom_add = None;
        self.passerby_custom_sub = None;
        Ok(convert_adaptive_patches(adaptive, source_crop))
    }
}

fn match_pre_rendered_hd_roi(
    hd_rois: &[PreRenderedHdRoi],
    rect_norm: [f32; 4],
) -> Option<RgbImage> {
    hd_rois
        .iter()
        .find(|r| {
            (r.rect_norm[0] - rect_norm[0]).abs() < 0.015
                && (r.rect_norm[1] - rect_norm[1]).abs() < 0.015
                && (r.rect_norm[2] - rect_norm[2]).abs() < 0.015
                && (r.rect_norm[3] - rect_norm[3]).abs() < 0.015
        })
        .map(|r| r.rgb.clone())
}

/// Restore solid deep-interior hero pixels (`>= inset_px` inside `coarse > 127` with `coarse >= 220`)
/// when the Guided Filter fallback drops low-contrast dark garments below their coarse prior.
fn preserve_guided_hero_interior(refined: &mut GrayImage, coarse: &GrayImage, inset_px: u32) {
    let (w, h) = refined.dimensions();
    if w == 0 || h == 0 || inset_px == 0 {
        return;
    }
    let mut inv = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let is_fg = coarse.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD;
            inv.put_pixel(x, y, image::Luma([if is_fg { 0 } else { MASK_ON }]));
        }
    }
    let outer_rim = dilate_disk_mask(&inv, inset_px);
    for y in 0..h {
        for x in 0..w {
            if outer_rim.get_pixel(x, y)[0] == 0 {
                let c = coarse.get_pixel(x, y)[0];
                if c >= 220 {
                    let dst = refined.get_pixel_mut(x, y);
                    if dst[0] < c {
                        dst[0] = c;
                    }
                }
            }
        }
    }
}

fn coarse_mask_boxes(mask: &GrayImage, min_pixels: u32) -> Vec<[u32; 4]> {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let stride = (w.max(h) / 256).clamp(1, 8);
    let gw = (w + stride - 1) / stride;
    let gh = (h + stride - 1) / stride;
    let mut grid = vec![0u8; (gw * gh) as usize];
    for y in 0..h {
        let gy = y / stride;
        for x in 0..w {
            if mask.get_pixel(x, y)[0] > 127 {
                grid[(gy * gw + x / stride) as usize] = 1;
            }
        }
    }
    let mut visited = vec![false; (gw * gh) as usize];
    let mut boxes = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    for sy in 0..gh {
        for sx in 0..gw {
            let si = (sy * gw + sx) as usize;
            if grid[si] == 0 || visited[si] {
                continue;
            }
            visited[si] = true;
            queue.push_back((sx, sy));
            let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
            let mut cnt = 0u32;
            while let Some((cx, cy)) = queue.pop_front() {
                cnt += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as u32) < gw && (ny as u32) < gh {
                        let ni = (ny as u32 * gw + nx as u32) as usize;
                        if grid[ni] != 0 && !visited[ni] {
                            visited[ni] = true;
                            queue.push_back((nx as u32, ny as u32));
                        }
                    }
                }
            }
            if cnt * stride * stride >= min_pixels {
                boxes.push([
                    x0 * stride,
                    y0 * stride,
                    ((x1 + 1) * stride).min(w),
                    ((y1 + 1) * stride).min(h),
                ]);
            }
        }
    }
    let gap = 24u32;
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let a = boxes[i];
                let b = boxes[j];
                if a[0] <= b[2].saturating_add(gap)
                    && b[0] <= a[2].saturating_add(gap)
                    && a[1] <= b[3].saturating_add(gap)
                    && b[1] <= a[3].saturating_add(gap)
                {
                    boxes[i] = [
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ];
                    boxes.remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    boxes
}

fn convert_adaptive_patches(
    adaptive: Vec<AdaptivePatch>,
    source_crop: Option<pm_engine::crop::CropSettings>,
) -> Vec<AiInpaintPatch> {
    adaptive
        .into_iter()
        .map(|p| AiInpaintPatch {
            rect_norm: p.rect_norm,
            width: p.rgba.width(),
            height: p.rgba.height(),
            rgba: p.rgba.into_raw(),
            base_alpha: None,
            cached_png_b64: None,
            cached_base_alpha_b64: None,
            source_crop,
        })
        .collect()
}
