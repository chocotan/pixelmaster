//! AI Object Removal (SAM 2 + LaMa / Fast Harmonic) and One-Click Passerby Removal
//! command bridge, organized into preparation, execution, and commit phases.

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result};
use pm_engine::crop::CropSettings;

use crate::ai_remove::{self, MaskTarget, SubjectProtectMode};
use crate::repair::AiInpaintPatch;
use crate::Session;

const AI_REMOVE_REFERENCE_MAX_EDGE: u32 = 1536;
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
    /// Execute AI Object Removal (SAM 2 + Adaptive LaMa / Fast Harmonic) and One-Click Passerby Removal
    /// (YOLOv8n-Pose + Depth Anything V2 + SAM 2 + Adaptive LaMa) commands.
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
                points, r#box, dilate_px, subject_protect, outer_edge_optimize,
            } => self.execute_segment_object(
                &points, r#box, dilate_px, subject_protect.as_deref(), outer_edge_optimize,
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
                let (mw, mh) = self.ai_remove_mask_dimensions()?;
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

    // ── Preparation phase ──────────────────────────────────────────────────

    /// Zero-render mask dimensions matching `current_rgb_for_ai_remove()` (max edge 1536),
    /// used by mask editing/preview commands so brushing or dragging dilation never triggers a GPU render.
    fn ai_remove_mask_dimensions(&self) -> Result<(u32, u32)> {
        let (cw, ch) = self.cropped_source_dimensions(None)?;
        let scale = (AI_REMOVE_REFERENCE_MAX_EDGE as f64 / cw.max(ch).max(1) as f64).min(1.0);
        let pw = ((cw as f64 * scale).round() as u32).max(AI_REMOVE_MIN_EDGE);
        let ph = ((ch as f64 * scale).round() as u32).max(AI_REMOVE_MIN_EDGE);
        Ok((pw, ph))
    }

    fn ai_remove_protect_mask(
        &self, w: u32, h: u32, subject_protect: Option<&str>, outer_edge_optimize: Option<bool>,
    ) -> Option<image::GrayImage> {
        let crop = self.active_crop(None);
        let mut params = self.latest_recipe.as_deref().map(|r| r.params.clone()).unwrap_or_default();
        params.crop = crop;
        let lens_override = self
            .latest_recipe
            .as_deref()
            .and_then(|r| r.lens_profile_override.as_deref());
        let optical = self.resolve_optical_lut_for_recipe_params(&params, lens_override);
        ai_remove::build_subject_protect_mask_with_optical(
            self.doc.analysis.as_deref(), Some(&params), optical, w, h,
            SubjectProtectMode::parse(subject_protect), outer_edge_optimize.unwrap_or(true),
        )
    }

    /// Build a current-state sRGB image (including prior repair strokes & AI erasures)
    /// for AI Object Removal (SAM 2 + LaMa) and One-Click Passerby Removal (Depth V2 + SAM 2 + LaMa).
    fn current_rgb_for_ai_remove(&mut self) -> Result<image::RgbImage> {
        let (mut rgba, w, h) = self
            .cropped_reference_rgba(AI_REMOVE_REFERENCE_MAX_EDGE, None)?
            .context("no photo loaded")?;
        if self.tools.repair.is_active() {
            self.tools.repair.apply_full(&mut rgba, w, h);
        }
        let mut rgb = image::RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgb.put_pixel(x, y, image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]]));
            }
        }
        Ok(rgb)
    }

    fn prepare_ai_remove_runtime(&mut self, keep_sessions: usize) -> Result<PathBuf> {
        self.configure_ai_runtime()?;
        self.retouch.trim_resident_sessions(keep_sessions);
        Ok(self.config.models()?.to_path_buf())
    }

    fn passerby_crop_frame(&self, ai_src_size: Option<(u32, u32)>) -> Option<pm_engine::crop::CropFrame> {
        self.sync.last_params.as_ref().and_then(|p| {
            if p.crop == CropSettings::default() {
                return None;
            }
            let (sw, sh) = ai_src_size.or_else(|| self.doc.source_dimensions().ok())?;
            p.crop.frame(pm_engine::crop::SourceSize { width: sw, height: sh }).ok()
        })
    }

    // ── Execution phase ────────────────────────────────────────────────────

    fn execute_mask_edit(
        &mut self, op: MaskEditOp<'_>, target: Option<&str>, candidate_ids: &[usize],
        dilate_px: Option<u32>, subject_protect: Option<&str>, outer_edge_optimize: Option<bool>,
    ) -> Result<String> {
        let (mw, mh) = self.ai_remove_mask_dimensions()?;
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
    ) -> Result<String> {
        let models_dir = self.prepare_ai_remove_runtime(OBJECT_TRIM_SESSIONS)?;
        let photo_path = self.doc.path.clone().context("no photo loaded")?;
        let repair_rev = self.tools.repair.revision();
        let rgb = self.current_rgb_for_ai_remove()?;
        let protect =
            self.ai_remove_protect_mask(rgb.width(), rgb.height(), subject_protect, outer_edge_optimize);
        let res = self.tools.ai_remove.segment_object(
            &models_dir, &photo_path, repair_rev, &rgb, points, r#box,
            dilate_px.unwrap_or(DEFAULT_DILATE_PX), protect.as_ref(),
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
        let patches = self.tools.ai_remove.erase_object(
            &models_dir, &rgb, protect.as_ref(), dilate_px, feather_px, engine_mode,
        )?;
        Ok(self.commit_ai_patches(patches))
    }

    fn execute_detect_passersby(&mut self) -> Result<String> {
        let models_dir = self.prepare_ai_remove_runtime(PASSERBY_TRIM_SESSIONS)?;
        let photo_path = self.doc.path.clone().context("no photo loaded")?;
        let repair_rev = self.tools.repair.revision();
        let rgb = self.current_rgb_for_ai_remove()?;
        let ai_ctx = self.doc.analysis.as_ref().map(|a| a.context.clone());
        let ai_src_size = self.doc.analysis.as_ref().map(|a| (a.source_width, a.source_height));
        let crop_frame = self.passerby_crop_frame(ai_src_size);
        let res = self.tools.ai_remove.detect_passersby(
            &models_dir, &photo_path, repair_rev, &rgb, ai_ctx.as_ref(), ai_src_size, crop_frame,
        )?;
        Ok(res.to_string())
    }

    fn execute_erase_passersby(
        &mut self, candidate_ids: &[usize], dilate_px: Option<u32>, feather_px: Option<u32>,
    ) -> Result<String> {
        let models_dir = self.prepare_ai_remove_runtime(PASSERBY_TRIM_SESSIONS)?;
        let rgb = self.current_rgb_for_ai_remove()?;
        let patches = self.tools.ai_remove.erase_passersby(
            &models_dir, &rgb, candidate_ids, dilate_px, feather_px,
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

    // ── Commit phase ───────────────────────────────────────────────────────

    fn repair_ai_status_json(&self) -> serde_json::Value {
        serde_json::json!({
            "active": self.tools.repair.is_active(),
            "count": self.tools.repair.count(),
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
        self.retouch_revision.fetch_add(1, Ordering::Relaxed);
        serde_json::json!({ "ok": true, "revision": self.tools.repair.revision() }).to_string()
    }
}
