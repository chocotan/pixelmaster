//! AI Object Removal (SAM 2 + LaMa / Fast Harmonic) and One-Click Passerby Removal
//! command bridge (both legacy JSON interface and lock-free typed native API).

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use anyhow::{ensure, Context, Result};
use pm_engine::crop::CropSettings;
use pm_render_contract::gpu_budget::GpuPriority;

use crate::ai_remove::{
    self, AiRemoveOutcome, AiRemoveRequest, AiRemoveResult, AiRemoveRgbKey, MaskTarget,
    PreRenderedHdRoi, PreparedAiRemove, SubjectProtectMode,
};
use crate::repair::{AiInpaintPatch, RepairState};
use crate::runtime::analysis_models::SharedAnalysisModels;
use crate::{Recipe, Session};

const AI_REMOVE_REFERENCE_MAX_EDGE: u32 = 1536;
const AI_REMOVE_HD_ROI_MAX_EDGE: u32 = 1024;
const AI_REMOVE_MIN_EDGE: u32 = 16;
const DEFAULT_DILATE_PX: u32 = 14;
const DEFAULT_ERASE_BACK_FEATHER: f32 = 0.35;
const DEFAULT_ERASE_BACK_OPACITY: f32 = 1.0;
const OBJECT_TRIM_SESSIONS: usize = 2;
const PASSERBY_TRIM_SESSIONS: usize = 1;
const MASK_ACTIVE_THRESHOLD: u8 = 127;

#[derive(serde::Deserialize)]
#[serde(tag = "action", rename_all = "camelCase")]
enum AiRemoveCmd {
    Status,
    ClearSelection,
    SegmentObject {
        #[serde(default)] points: Vec<pm_ai::sam2::Sam2Point>,
        #[serde(default)] r#box: Option<[f32; 4]>,
        #[serde(default, rename = "dilatePx")] dilate_px: Option<u32>,
        #[serde(default, rename = "subjectProtect")] subject_protect: Option<String>,
        #[serde(default, rename = "outerEdgeOptimize")] outer_edge_optimize: Option<bool>,
        #[serde(default)] additive: bool,
    },
    BrushMaskStroke {
        #[serde(default)] target: Option<String>,
        points: Vec<[f32; 2]>,
        radius: f32,
        #[serde(default = "default_true")] add: bool,
        #[serde(default, rename = "candidateIds")] candidate_ids: Vec<usize>,
        #[serde(default, rename = "dilatePx")] dilate_px: Option<u32>,
        #[serde(default, rename = "subjectProtect")] subject_protect: Option<String>,
        #[serde(default, rename = "outerEdgeOptimize")] outer_edge_optimize: Option<bool>,
    },
    InvertMask {
        #[serde(default)] target: Option<String>,
        #[serde(default, rename = "candidateIds")] candidate_ids: Vec<usize>,
        #[serde(default, rename = "dilatePx")] dilate_px: Option<u32>,
        #[serde(default, rename = "subjectProtect")] subject_protect: Option<String>,
        #[serde(default, rename = "outerEdgeOptimize")] outer_edge_optimize: Option<bool>,
    },
    ClearMask { #[serde(default)] target: Option<String> },
    PreviewMask {
        #[serde(default)] target: Option<String>,
        #[serde(default, rename = "candidateIds")] candidate_ids: Vec<usize>,
        #[serde(default, rename = "dilatePx")] dilate_px: Option<u32>,
        #[serde(default, rename = "subjectProtect")] subject_protect: Option<String>,
        #[serde(default, rename = "outerEdgeOptimize")] outer_edge_optimize: Option<bool>,
    },
    EraseObject {
        #[serde(default, rename = "dilatePx")] dilate_px: Option<u32>,
        #[serde(default, rename = "featherPx")] feather_px: Option<u32>,
        #[serde(default)] engine: Option<String>,
        #[serde(default, rename = "subjectProtect")] subject_protect: Option<String>,
        #[serde(default, rename = "outerEdgeOptimize")] outer_edge_optimize: Option<bool>,
    },
    DetectPassersby,
    PreviewPasserbySelection {
        #[serde(rename = "candidateIds")] candidate_ids: Vec<usize>,
        #[serde(default, rename = "dilatePx")] dilate_px: Option<u32>,
    },
    ErasePassersby {
        #[serde(rename = "candidateIds")] candidate_ids: Vec<usize>,
        #[serde(default, rename = "dilatePx")] dilate_px: Option<u32>,
        #[serde(default, rename = "featherPx")] feather_px: Option<u32>,
    },
    EraseBackStroke {
        points: Vec<[f32; 2]>,
        radius: f32,
        #[serde(default = "default_erase_back_feather")] feather: f32,
        #[serde(default = "default_erase_back_opacity")] opacity: f32,
        #[serde(default)] restore: bool,
    },
    CommitSession,
}

enum MaskEditOp<'a> {
    Brush { points: &'a [[f32; 2]], radius: f32, add: bool },
    Invert,
    Preview,
}

fn default_true() -> bool { true }
fn default_erase_back_feather() -> f32 { DEFAULT_ERASE_BACK_FEATHER }
fn default_erase_back_opacity() -> f32 { DEFAULT_ERASE_BACK_OPACITY }

impl Session {
    // ── Native lock-free 3-phase API (for pm-desktop's `pm-ai-remove` thread) ──

    /// Compute canonical AI-removal mask dimensions for an explicit `Recipe`'s crop.
    pub fn ai_remove_mask_dimensions_for_recipe(&self, recipe: &Recipe) -> Result<(u32, u32)> {
        self.ai_remove_mask_dimensions_for_crop(Some(recipe.params.crop))
    }

    /// Build a subject protection mask for an explicit `Recipe` (used for HD ROI pre-planning).
    pub fn ai_remove_protect_mask_for_recipe(
        &self,
        recipe: &Recipe,
        w: u32,
        h: u32,
        mode: SubjectProtectMode,
        outer_edge_optimize: bool,
    ) -> Option<image::GrayImage> {
        let optical = self.resolve_optical_lut_for_recipe_params(
            &recipe.params,
            recipe.lens_profile_override.as_deref(),
        );
        ai_remove::build_subject_protect_mask_with_optical(
            self.doc.analysis.as_deref(),
            Some(&recipe.params),
            optical,
            w,
            h,
            mode,
            outer_edge_optimize,
        )
    }

    /// Execute fast session-only repair mutations (`EraseBackStroke`, `ClearAiPatches`,
    /// `ClearAllRepair`) directly under the short lock without spinning up ONNX models.
    pub fn execute_ai_remove_session_only(
        &mut self,
        recipe: &Recipe,
        request: &AiRemoveRequest,
    ) -> Result<AiRemoveResult> {
        let _lease = self.cancel.enter(None)?;
        if let Ok((sw, sh)) = self.doc.source_dimensions() {
            self.tools
                .repair
                .set_render_crop_context([sw, sh], recipe.params.crop);
        }
        let changed = match request {
            AiRemoveRequest::EraseBackStroke {
                points,
                radius,
                feather,
                opacity,
                restore,
            } => {
                let (cw, ch) = self.cropped_source_dimensions(Some(recipe.params.crop))?;
                let mapped: Vec<[f32; 2]> = if self.tools.liquify.is_active() {
                    points
                        .iter()
                        .map(|&p| self.tools.liquify.map_display_to_repair(p))
                        .collect()
                } else {
                    points.clone()
                };
                self.tools.repair.erase_back_last_ai_patch(
                    &mapped, *radius, *feather, *opacity, *restore, cw, ch,
                )
            }
            AiRemoveRequest::ClearAiPatches => self.tools.repair.clear_ai_patches(),
            AiRemoveRequest::ClearAllRepair => self.tools.repair.clear(),
            _ => anyhow::bail!("request requires lock-free AI worker execution"),
        };
        if changed {
            self.retouch_revision.fetch_add(1, Ordering::AcqRel);
            self.invalidate_global_histogram();
        }
        Ok(AiRemoveResult {
            overlay: None,
            has_mask: false,
            object_iou: None,
            candidates: None,
            depth_used: None,
            repair_changed: changed,
            repair_count: self.tools.repair.count(),
            ai_patch_count: self.tools.repair.ai_patch_op_count(),
            has_recent_ai_patch: self.tools.repair.has_recent_ai_patches(),
            exported_repair_state: changed
                .then(|| self.tools.repair.export_state_json())
                .flatten(),
        })
    }

    /// Phase 1 (short `Session` lock): capture everything `AiRemoveWorker::execute` needs so
    /// heavy ONNX inference runs completely lock-free without blocking preview or analysis.
    pub fn prepare_ai_remove(
        &mut self,
        recipe: &Recipe,
        request: AiRemoveRequest,
        cached_rgb_key: Option<&AiRemoveRgbKey>,
        hd_roi_rects: &[[f32; 4]],
    ) -> Result<PreparedAiRemove> {
        let _lease = self.cancel.enter(None)?;
        let photo_path = self.doc.path.clone().context("no photo loaded")?;
        if matches!(
            request,
            AiRemoveRequest::EraseObject { .. } | AiRemoveRequest::ErasePassersby { .. }
        ) {
            ensure!(
                !self.tools.repair.at_capacity(),
                "修复与消除已达 {} 步上限，请先清空部分记录",
                RepairState::max_operations()
            );
        }
        let (mw, mh) = self.ai_remove_mask_dimensions_for_crop(Some(recipe.params.crop))?;
        let repair_rev = self.tools.repair.revision();
        let recipe_digest = pm_cache::sha256_bytes(&serde_json::to_vec(recipe)?);
        let rgb_key = AiRemoveRgbKey {
            photo_path: photo_path.clone(),
            recipe_digest,
            repair_rev,
            width: mw,
            height: mh,
        };

        let needs_models = matches!(
            request,
            AiRemoveRequest::SegmentObject { .. }
                | AiRemoveRequest::DetectPassersby { .. }
                | AiRemoveRequest::ErasePassersby { .. }
                | AiRemoveRequest::EraseObject {
                    engine: ai_remove::AiRemoveEngine::Deep,
                    ..
                }
        );
        let models_dir = if needs_models {
            let keep = if matches!(
                request,
                AiRemoveRequest::DetectPassersby { .. } | AiRemoveRequest::ErasePassersby { .. }
            ) {
                PASSERBY_TRIM_SESSIONS
            } else {
                OBJECT_TRIM_SESSIONS
            };
            let dir = self.prepare_ai_remove_runtime(keep)?;
            // Reclaim idle analysis & retouch sessions across all GPUs before heavy SAM2/Depth/LaMa work.
            crate::runtime::analysis_models::unload_idle_analysis_models_all();
            crate::runtime::analysis_models::unload_idle_analysis_models(
                &self.cache_hub.gpu_coordinator(),
            );
            for coord in crate::runtime::all_global_gpu_coordinators() {
                let _ = self.retouch_pool.unload_idle_models(coord.as_ref());
            }
            let _ = self
                .retouch_pool
                .unload_idle_models(self.cache_hub.gpu_coordinator().as_ref());
            Some(dir)
        } else {
            self.config.models_dir.clone()
        };

        let reference_rgb = if request.needs_reference_rgb() && cached_rgb_key != Some(&rgb_key) {
            Some(self.render_ai_remove_reference_rgb(recipe, mw, mh)?)
        } else {
            None
        };

        let (protect_mode, outer_edge) = match &request {
            AiRemoveRequest::SegmentObject {
                subject_protect,
                outer_edge_optimize,
                ..
            }
            | AiRemoveRequest::BrushMaskStroke {
                subject_protect,
                outer_edge_optimize,
                ..
            }
            | AiRemoveRequest::InvertMask {
                subject_protect,
                outer_edge_optimize,
                ..
            }
            | AiRemoveRequest::PreviewMask {
                subject_protect,
                outer_edge_optimize,
                ..
            }
            | AiRemoveRequest::EraseObject {
                subject_protect,
                outer_edge_optimize,
                ..
            } => (*subject_protect, *outer_edge_optimize),
            _ => (SubjectProtectMode::None, true),
        };
        let protect_mask = self.ai_remove_protect_mask_for_recipe(
            recipe,
            mw,
            mh,
            protect_mode,
            outer_edge,
        );

        let needs_semantic_person = matches!(
            request,
            AiRemoveRequest::DetectPassersby { .. }
                | AiRemoveRequest::ErasePassersby { .. }
                | AiRemoveRequest::EraseObject {
                    engine: crate::ai_remove::AiRemoveEngine::Deep,
                    ..
                }
        );
        let semantic_person_mask = if needs_semantic_person {
            let optical = self.resolve_optical_lut_for_recipe_params(
                &recipe.params, recipe.lens_profile_override.as_deref(),
            );
            ai_remove::project_subject_mask(
                self.doc.analysis.as_deref(), Some(&recipe.params), optical, mw, mh,
                SubjectProtectMode::Subject, false, true,
            )
        } else {
            None
        };

        let (norm_faces, shared_models) = if matches!(request, AiRemoveRequest::DetectPassersby { .. })
        {
            let optical = self.resolve_optical_lut_for_recipe_params(
                &recipe.params,
                recipe.lens_profile_override.as_deref(),
            );
            let mapper = self.doc.analysis.as_deref().and_then(|a| {
                crate::masks::OutputToSourceMapper::new(a, &recipe.params)
                    .ok()
                    .map(|m| m.with_optical(optical))
            });
            let ai_src_size = self
                .doc
                .analysis
                .as_ref()
                .map(|a| (a.source_width, a.source_height));
            let crop_frame = self.crop_frame_for_settings(recipe.params.crop, ai_src_size);
            let faces = self
                .doc
                .analysis
                .as_ref()
                .map(|a| a.context.faces.as_slice())
                .unwrap_or(&[]);
            let projected = ai_remove::project_faces_with_mapper(
                faces,
                mapper.as_ref(),
                (mw, mh),
                ai_src_size,
                crop_frame,
            );
            let shared = models_dir.as_ref().map(|dir| {
                let cpu = matches!(self.config.backend, crate::Backend::Cpu);
                SharedAnalysisModels::new(
                    dir.clone(),
                    cpu,
                    self.cache_hub.clone(),
                    GpuPriority::Foreground,
                    None,
                )
            });
            (projected, shared)
        } else {
            (Vec::new(), None)
        };

        let mut hd_rois = Vec::new();
        if !hd_roi_rects.is_empty() {
            let (full_w, full_h) = self.cropped_source_dimensions(Some(recipe.params.crop))?;
            if full_w > mw || full_h > mh {
                for &rect in hd_roi_rects {
                    if let Ok(Some(rgb)) =
                        self.render_ai_remove_hd_roi(recipe, rect, AI_REMOVE_HD_ROI_MAX_EDGE)
                    {
                        hd_rois.push(PreRenderedHdRoi {
                            rect_norm: rect,
                            rgb,
                        });
                    }
                }
            }
        }

        let liquify = self
            .tools
            .liquify
            .is_active()
            .then(|| self.tools.liquify.clone());

        Ok(PreparedAiRemove {
            request,
            models_dir,
            photo_path,
            repair_rev,
            mask_size: (mw, mh),
            rgb_key,
            reference_rgb,
            protect_mask,
            semantic_person_mask,
            norm_faces,
            shared_models,
            liquify,
            source_crop: recipe.params.crop,
            hd_rois,
        })
    }

    /// Phase 3 (short `Session` lock): commit completed AI removal patches into `RepairState`.
    pub fn commit_ai_remove(&mut self, outcome: AiRemoveOutcome) -> Result<AiRemoveResult> {
        let mut repair_changed = false;
        if let Some(patches) = outcome.patches_to_commit {
            ensure!(
                !self.tools.repair.at_capacity(),
                "修复与消除已达 {} 步上限，请先清空部分记录",
                RepairState::max_operations()
            );
            repair_changed = self.tools.repair.push_ai_patches(patches);
        } else if outcome.repair_cleared {
            repair_changed = self.tools.repair.clear_ai_patches();
        }
        if repair_changed {
            self.retouch_revision.fetch_add(1, Ordering::AcqRel);
            self.invalidate_global_histogram();
        }
        Ok(AiRemoveResult {
            overlay: outcome.overlay,
            has_mask: outcome.has_mask,
            object_iou: outcome.object_iou,
            candidates: outcome.candidates,
            depth_used: outcome.depth_used,
            repair_changed,
            repair_count: self.tools.repair.count(),
            ai_patch_count: self.tools.repair.ai_patch_op_count(),
            has_recent_ai_patch: self.tools.repair.has_recent_ai_patches(),
            exported_repair_state: repair_changed
                .then(|| self.tools.repair.export_state_json())
                .flatten(),
        })
    }

    // ── Legacy JSON command facade (retained for compatibility) ────────────

    /// Execute AI Object Removal (SAM 2 + Adaptive LaMa / Fast Harmonic) and One-Click Passerby Removal
    /// (D-FINE-S + Depth Anything V2 + SAM 2 + Adaptive LaMa) commands.
    pub fn ai_remove_command(&mut self, json: &str) -> Result<String> {
        let _lease = self.cancel.enter(None)?;
        let cmd: AiRemoveCmd = serde_json::from_str(json).context("parse ai_remove command")?;
        let revision = self.tools.repair.revision();
        if let Some(path) = self.doc.path.as_deref() {
            self.tools.ai_remove.bind_photo(path, revision);
        }
        let result = match cmd {
            AiRemoveCmd::Status => Ok(ai_remove::AiRemoveRuntime::capabilities(
                self.config.models_dir.as_deref(),
            )
            .to_string()),
            AiRemoveCmd::ClearSelection => {
                self.tools.ai_remove.clear_selection();
                Ok(serde_json::json!({ "ok": true }).to_string())
            }
            AiRemoveCmd::SegmentObject {
                points, r#box, dilate_px, subject_protect, outer_edge_optimize, additive,
            } => self.execute_segment_object(
                &points, r#box, dilate_px, subject_protect.as_deref(), outer_edge_optimize, additive,
            ),
            AiRemoveCmd::BrushMaskStroke {
                target, points, radius, add, candidate_ids, dilate_px, subject_protect, outer_edge_optimize,
            } => self.execute_mask_edit(
                MaskEditOp::Brush { points: &points, radius, add },
                target.as_deref(), &candidate_ids, dilate_px, subject_protect.as_deref(), outer_edge_optimize,
            ),
            AiRemoveCmd::InvertMask {
                target, candidate_ids, dilate_px, subject_protect, outer_edge_optimize,
            } => self.execute_mask_edit(
                MaskEditOp::Invert,
                target.as_deref(), &candidate_ids, dilate_px, subject_protect.as_deref(), outer_edge_optimize,
            ),
            AiRemoveCmd::ClearMask { target } => {
                self.tools.ai_remove.clear_target_mask(MaskTarget::parse(target.as_deref()));
                Ok(serde_json::json!({ "ok": true, "overlayDataUrl": null, "hasMask": false }).to_string())
            }
            AiRemoveCmd::PreviewMask {
                target, candidate_ids, dilate_px, subject_protect, outer_edge_optimize,
            } => self.execute_mask_edit(
                MaskEditOp::Preview,
                target.as_deref(), &candidate_ids, dilate_px, subject_protect.as_deref(), outer_edge_optimize,
            ),
            AiRemoveCmd::EraseObject {
                dilate_px, feather_px, engine, subject_protect, outer_edge_optimize,
            } => self.execute_erase_object(
                dilate_px, feather_px, engine.as_deref(), subject_protect.as_deref(), outer_edge_optimize,
            ),
            AiRemoveCmd::DetectPassersby => self.execute_detect_passersby(),
            AiRemoveCmd::PreviewPasserbySelection { candidate_ids, dilate_px } => {
                let (mw, mh) = self.ai_remove_mask_dimensions_for_crop(None)?;
                let overlay = self.tools.ai_remove.render_passerby_overlay_with_edits(
                    mw, mh, &candidate_ids, dilate_px.unwrap_or(DEFAULT_DILATE_PX),
                )?;
                let has_mask = self
                    .tools
                    .ai_remove
                    .compose_passerby_raw_mask(mw, mh, &candidate_ids)
                    .pixels()
                    .any(|p| p[0] > MASK_ACTIVE_THRESHOLD);
                Ok(serde_json::json!({ "overlayDataUrl": overlay, "hasMask": has_mask }).to_string())
            }
            AiRemoveCmd::ErasePassersby { candidate_ids, dilate_px, feather_px } => {
                self.execute_erase_passersby(&candidate_ids, dilate_px, feather_px)
            }
            AiRemoveCmd::EraseBackStroke { points, radius, feather, opacity, restore } => {
                Ok(self.execute_erase_back_stroke(&points, radius, feather, opacity, restore))
            }
            AiRemoveCmd::CommitSession => Ok(self.commit_ai_remove_session()),
        };
        if revision != self.tools.repair.revision() {
            self.invalidate_global_histogram();
        }
        result
    }

    // ── Shared helpers ─────────────────────────────────────────────────────

    fn ai_remove_mask_dimensions_for_crop(&self, crop: Option<CropSettings>) -> Result<(u32, u32)> {
        let (cw, ch) = self.cropped_source_dimensions(crop)?;
        let scale = (AI_REMOVE_REFERENCE_MAX_EDGE as f64 / cw.max(ch).max(1) as f64).min(1.0);
        let pw = ((cw as f64 * scale).round() as u32).max(AI_REMOVE_MIN_EDGE);
        let ph = ((ch as f64 * scale).round() as u32).max(AI_REMOVE_MIN_EDGE);
        Ok((pw, ph))
    }

    fn active_recipe_snapshot(&self) -> Recipe {
        let mut recipe = self
            .latest_recipe
            .as_deref()
            .cloned()
            .unwrap_or_default();
        recipe.params.crop = self.active_crop(None);
        recipe
    }

    fn ai_remove_protect_mask(
        &self, w: u32, h: u32, subject_protect: Option<&str>, outer_edge_optimize: Option<bool>,
    ) -> Option<image::GrayImage> {
        let recipe = self.active_recipe_snapshot();
        self.ai_remove_protect_mask_for_recipe(
            &recipe,
            w,
            h,
            SubjectProtectMode::parse(subject_protect),
            outer_edge_optimize.unwrap_or(true),
        )
    }

    fn current_rgb_for_ai_remove(&mut self) -> Result<image::RgbImage> {
        let recipe = self.active_recipe_snapshot();
        let (mw, mh) = self.ai_remove_mask_dimensions_for_crop(Some(recipe.params.crop))?;
        self.render_ai_remove_reference_rgb(&recipe, mw, mh)
    }

    fn prepare_ai_remove_runtime(&mut self, keep_sessions: usize) -> Result<PathBuf> {
        self.configure_ai_runtime()?;
        self.retouch.trim_resident_sessions(keep_sessions);
        Ok(self.config.models()?.to_path_buf())
    }

    fn crop_frame_for_settings(
        &self,
        crop: CropSettings,
        ai_src_size: Option<(u32, u32)>,
    ) -> Option<pm_engine::crop::CropFrame> {
        if crop == CropSettings::default() {
            return None;
        }
        let (sw, sh) = ai_src_size.or_else(|| self.doc.source_dimensions().ok())?;
        crop.frame(pm_engine::crop::SourceSize { width: sw, height: sh })
            .ok()
    }

    // ── Legacy execution phase ─────────────────────────────────────────────

    fn execute_mask_edit(
        &mut self, op: MaskEditOp<'_>, target: Option<&str>, candidate_ids: &[usize],
        dilate_px: Option<u32>, subject_protect: Option<&str>, outer_edge_optimize: Option<bool>,
    ) -> Result<String> {
        let (mw, mh) = self.ai_remove_mask_dimensions_for_crop(None)?;
        let protect = self.ai_remove_protect_mask(mw, mh, subject_protect, outer_edge_optimize);
        let mask_target = MaskTarget::parse(target);
        let dilate = dilate_px.unwrap_or(DEFAULT_DILATE_PX);
        let res = match op {
            MaskEditOp::Brush { points, radius, add } => self.tools.ai_remove.brush_mask_stroke(
                mask_target, mw, mh, points, radius, add, candidate_ids, dilate, protect.as_ref(),
            )?,
            MaskEditOp::Invert => self.tools.ai_remove.invert_mask(
                mask_target, mw, mh, candidate_ids, dilate, protect.as_ref(),
            )?,
            MaskEditOp::Preview => self.tools.ai_remove.preview_mask(
                mask_target, mw, mh, candidate_ids, dilate, protect.as_ref(),
            )?,
        };
        Ok(res.to_string())
    }

    fn execute_segment_object(
        &mut self, points: &[pm_ai::sam2::Sam2Point], r#box: Option<[f32; 4]>,
        dilate_px: Option<u32>, subject_protect: Option<&str>, outer_edge_optimize: Option<bool>,
        additive: bool,
    ) -> Result<String> {
        let models_dir = self.prepare_ai_remove_runtime(OBJECT_TRIM_SESSIONS)?;
        let photo_path = self.doc.path.clone().context("no photo loaded")?;
        let repair_rev = self.tools.repair.revision();
        let rgb = self.current_rgb_for_ai_remove()?;
        let protect =
            self.ai_remove_protect_mask(rgb.width(), rgb.height(), subject_protect, outer_edge_optimize);
        let res = self.tools.ai_remove.segment_object(
            &models_dir, &photo_path, repair_rev, &rgb, points, r#box,
            dilate_px.unwrap_or(DEFAULT_DILATE_PX), protect.as_ref(), additive,
        )?;
        Ok(res.to_string())
    }

    fn execute_erase_object(
        &mut self, dilate_px: Option<u32>, feather_px: Option<u32>, engine: Option<&str>,
        subject_protect: Option<&str>, outer_edge_optimize: Option<bool>,
    ) -> Result<String> {
        let models_dir = self.prepare_ai_remove_runtime(OBJECT_TRIM_SESSIONS)?;
        let rgb = self.current_rgb_for_ai_remove()?;
        let protect =
            self.ai_remove_protect_mask(rgb.width(), rgb.height(), subject_protect, outer_edge_optimize);
        let engine_mode = match engine {
            Some("fast") => pm_ai::inpaint::InpaintEngine::Fast,
            _ => pm_ai::inpaint::InpaintEngine::Deep,
        };
        let source_crop = self.active_crop(None);
        let patches = self.tools.ai_remove.erase_object_ex(
            &models_dir,
            &rgb,
            protect.as_ref(),
            dilate_px,
            feather_px,
            outer_edge_optimize.unwrap_or(true),
            engine_mode,
            Some(source_crop),
            &[],
            &|| Ok(()),
        )?;
        Ok(self.commit_ai_patches(patches))
    }

    fn execute_detect_passersby(&mut self) -> Result<String> {
        let models_dir = self.prepare_ai_remove_runtime(PASSERBY_TRIM_SESSIONS)?;
        let photo_path = self.doc.path.clone().context("no photo loaded")?;
        let repair_rev = self.tools.repair.revision();
        let recipe = self.active_recipe_snapshot();
        let rgb = self.current_rgb_for_ai_remove()?;
        let ai_ctx = self.doc.analysis.as_ref().map(|a| a.context.clone());
        let ai_src_size = self.doc.analysis.as_ref().map(|a| (a.source_width, a.source_height));
        let crop_frame = self.crop_frame_for_settings(recipe.params.crop, ai_src_size);
        let optical = self.resolve_optical_lut_for_recipe_params(
            &recipe.params,
            recipe.lens_profile_override.as_deref(),
        );
        let mapper = self.doc.analysis.as_deref().and_then(|a| {
            crate::masks::OutputToSourceMapper::new(a, &recipe.params)
                .ok()
                .map(|m| m.with_optical(optical))
        });
        let sem_mask = self.ai_remove_protect_mask_for_recipe(
            &recipe,
            rgb.width(),
            rgb.height(),
            SubjectProtectMode::Subject,
            false,
        );
        let cpu = matches!(self.config.backend, crate::Backend::Cpu);
        let shared = SharedAnalysisModels::new(
            models_dir.clone(),
            cpu,
            self.cache_hub.clone(),
            GpuPriority::Foreground,
            None,
        );
        let res = self.tools.ai_remove.detect_passersby(
            &models_dir,
            &photo_path,
            repair_rev,
            &rgb,
            ai_ctx.as_ref(),
            mapper.as_ref(),
            ai_src_size,
            crop_frame,
            Some(shared),
            sem_mask.as_ref(),
        )?;
        Ok(res.to_string())
    }

    fn execute_erase_passersby(
        &mut self, candidate_ids: &[usize], dilate_px: Option<u32>, feather_px: Option<u32>,
    ) -> Result<String> {
        let models_dir = self.prepare_ai_remove_runtime(PASSERBY_TRIM_SESSIONS)?;
        let recipe = self.active_recipe_snapshot();
        let rgb = self.current_rgb_for_ai_remove()?;
        let sem_mask = self.ai_remove_protect_mask_for_recipe(
            &recipe,
            rgb.width(),
            rgb.height(),
            SubjectProtectMode::Subject,
            false,
        );
        let patches = self.tools.ai_remove.erase_passersby_ex(
            &models_dir,
            &rgb,
            candidate_ids,
            dilate_px,
            feather_px,
            sem_mask.as_ref(),
            Some(recipe.params.crop),
            &[],
            &|| Ok(()),
        )?;
        Ok(self.commit_ai_patches(patches))
    }

    fn execute_erase_back_stroke(
        &mut self, points: &[[f32; 2]], radius: f32, feather: f32, opacity: f32, restore: bool,
    ) -> String {
        let (cw, ch) = self.cropped_source_dimensions(None).unwrap_or((1, 1));
        let modified = self
            .tools
            .repair
            .erase_back_last_ai_patch(points, radius, feather, opacity, restore, cw, ch);
        if modified {
            self.retouch_revision.fetch_add(1, Ordering::Relaxed);
        }
        let mut payload = self.repair_ai_status_json();
        payload["modified"] = serde_json::Value::Bool(modified);
        payload.to_string()
    }

    // ── Legacy commit phase ────────────────────────────────────────────────

    fn repair_ai_status_json(&self) -> serde_json::Value {
        serde_json::json!({
            "active": self.tools.repair.is_active(),
            "count": self.tools.repair.count(),
            "aiPatchCount": self.tools.repair.ai_patch_op_count(),
            "canUndo": self.tools.repair.can_undo(),
            "canRedo": self.tools.repair.can_redo(),
            "revision": self.tools.repair.revision(),
            "hasRecentAiPatch": self.tools.repair.has_recent_ai_patches(),
        })
    }

    fn commit_ai_patches(&mut self, patches: Vec<AiInpaintPatch>) -> String {
        let patch_count = patches.len();
        self.tools.repair.push_ai_patches(patches);
        self.retouch_revision.fetch_add(1, Ordering::Relaxed);
        let mut payload = self.repair_ai_status_json();
        payload["erasedPatches"] = serde_json::json!(patch_count);
        payload.to_string()
    }

    fn commit_ai_remove_session(&mut self) -> String {
        self.tools.ai_remove.clear_selection();
        self.tools.ai_remove.unload_heavy_models();
        self.retouch_revision.fetch_add(1, Ordering::Relaxed);
        serde_json::json!({ "ok": true, "revision": self.tools.repair.revision() }).to_string()
    }
}
