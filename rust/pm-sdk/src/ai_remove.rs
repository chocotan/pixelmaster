//! AI Object Removal & One-Click Passerby Removal runtime orchestrator for `pm-sdk`.
//!
//! Lazily loads open-source Apache-2.0 ONNX models on demand:
//! - SAM 2 Hiera-Tiny (`sam2_hiera_tiny_encoder.onnx` + `sam2_hiera_tiny_decoder.onnx`)
//! - Depth Anything V2 Small (`depth_anything_v2_small.onnx`)
//! - Big-LaMa 512 (`inpaint_lama.onnx`)
//! - Shared pooled D-FINE-S (`person_detector`) for multi-person detection (up to 24 people)

mod blend;
mod crop;
mod inpaint;
mod mask;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage};
use pm_ai::{
    depth::DepthEstimator,
    inpaint::{InpaintEngine, LamaInpaint},
    matting_refine::MattingRefiner,
    model_paths::ModelCatalogSnapshot,
    passerby::ScoredPerson,
    sam2::{Sam2Embeddings, Sam2Point, Sam2Segmenter},
};
use pm_engine::crop::CropSettings;

use crate::liquify::LiquifyState;
use crate::operation::CancellationToken;
use crate::repair::AiInpaintPatch;
use crate::runtime::analysis_models::SharedAnalysisModels;
use crate::OverlayFrame;

pub(crate) use blend::overlay_rgba_to_frame;
pub(crate) use crop::project_faces_with_mapper;
pub(crate) use inpaint::PreRenderedHdRoi;
pub(crate) use mask::{build_subject_protect_mask_with_optical, project_subject_mask};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AiRemoveEngine {
    #[default]
    Deep,
    Fast,
}

impl From<AiRemoveEngine> for InpaintEngine {
    fn from(value: AiRemoveEngine) -> Self {
        match value {
            AiRemoveEngine::Deep => InpaintEngine::Deep,
            AiRemoveEngine::Fast => InpaintEngine::Fast,
        }
    }
}

/// Strongly-typed request for native desktop frontends (zero JSON/Base64 roundtrips).
#[derive(Debug, Clone)]
pub enum AiRemoveRequest {
    SegmentObject {
        points: Vec<Sam2Point>,
        box_norm: Option<[f32; 4]>,
        dilate_px: u32,
        subject_protect: SubjectProtectMode,
        outer_edge_optimize: bool,
        additive: bool,
    },
    BrushMaskStroke {
        target: MaskTarget,
        points: Vec<[f32; 2]>,
        radius: f32,
        add: bool,
        candidate_ids: Vec<usize>,
        dilate_px: u32,
        subject_protect: SubjectProtectMode,
        outer_edge_optimize: bool,
    },
    InvertMask {
        target: MaskTarget,
        candidate_ids: Vec<usize>,
        dilate_px: u32,
        subject_protect: SubjectProtectMode,
        outer_edge_optimize: bool,
    },
    ClearMask {
        target: MaskTarget,
    },
    PreviewMask {
        target: MaskTarget,
        candidate_ids: Vec<usize>,
        dilate_px: u32,
        subject_protect: SubjectProtectMode,
        outer_edge_optimize: bool,
    },
    EraseObject {
        dilate_px: u32,
        feather_px: Option<u32>,
        engine: AiRemoveEngine,
        subject_protect: SubjectProtectMode,
        outer_edge_optimize: bool,
    },
    DetectPassersby {
        dilate_px: u32,
    },
    PreviewPasserbySelection {
        candidate_ids: Vec<usize>,
        dilate_px: u32,
    },
    ErasePassersby {
        candidate_ids: Vec<usize>,
        dilate_px: u32,
        feather_px: Option<u32>,
    },
    EraseBackStroke {
        points: Vec<[f32; 2]>,
        radius: f32,
        feather: f32,
        opacity: f32,
        restore: bool,
    },
    ClearAiPatches,
    ClearAllRepair,
    ClearSelection,
    CommitSession,
}

impl AiRemoveRequest {
    pub fn needs_reference_rgb(&self) -> bool {
        matches!(
            self,
            Self::SegmentObject { .. }
                | Self::EraseObject { .. }
                | Self::DetectPassersby { .. }
                | Self::ErasePassersby { .. }
        )
    }

    pub fn needs_hd_rois(&self) -> Option<(MaskTarget, Vec<usize>, u32)> {
        match self {
            Self::EraseObject {
                engine: AiRemoveEngine::Deep,
                dilate_px,
                ..
            } => Some((MaskTarget::Object, Vec::new(), *dilate_px)),
            Self::ErasePassersby {
                candidate_ids,
                dilate_px,
                ..
            } => Some((MaskTarget::Passerby, candidate_ids.clone(), *dilate_px)),
            _ => None,
        }
    }

    pub fn is_fast_session_only(&self) -> bool {
        matches!(
            self,
            Self::EraseBackStroke { .. } | Self::ClearAiPatches | Self::ClearAllRepair
        )
    }
}

/// Content key identifying a cached AI-removal reference RGB frame inside `AiRemoveWorker`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AiRemoveRgbKey {
    pub photo_path: PathBuf,
    pub recipe_digest: [u8; 32],
    pub repair_rev: u64,
    pub width: u32,
    pub height: u32,
}

/// Snapshot prepared under a short `Session` lock, then executed completely lock-free inside
/// a dedicated `pm-ai-remove` worker thread.
pub struct PreparedAiRemove {
    pub(crate) request: AiRemoveRequest,
    pub(crate) models_dir: Option<PathBuf>,
    pub(crate) photo_path: PathBuf,
    pub(crate) repair_rev: u64,
    pub(crate) mask_size: (u32, u32),
    pub(crate) rgb_key: AiRemoveRgbKey,
    pub(crate) reference_rgb: Option<RgbImage>,
    pub(crate) protect_mask: Option<GrayImage>,
    pub(crate) semantic_person_mask: Option<GrayImage>,
    pub(crate) norm_faces: Vec<([f32; 4], f32)>,
    pub(crate) shared_models: Option<Arc<SharedAnalysisModels>>,
    pub(crate) liquify: Option<LiquifyState>,
    pub(crate) source_crop: CropSettings,
    pub(crate) hd_rois: Vec<PreRenderedHdRoi>,
}

/// Result produced lock-free by `AiRemoveWorker::execute`, ready for short-lock commit to `Session`.
pub struct AiRemoveOutcome {
    pub overlay: Option<OverlayFrame>,
    pub has_mask: bool,
    pub object_iou: Option<f32>,
    pub candidates: Option<Vec<ScoredPerson>>,
    pub depth_used: Option<bool>,
    pub patches_to_commit: Option<Vec<AiInpaintPatch>>,
    pub repair_cleared: bool,
}

/// Final response delivered back to `pm-desktop` after short-lock commit to `Session`.
pub struct AiRemoveResult {
    pub overlay: Option<OverlayFrame>,
    pub has_mask: bool,
    pub object_iou: Option<f32>,
    pub candidates: Option<Vec<ScoredPerson>>,
    pub depth_used: Option<bool>,
    pub repair_changed: bool,
    pub repair_count: usize,
    pub ai_patch_count: usize,
    pub has_recent_ai_patch: bool,
    pub exported_repair_state: Option<String>,
}

/// Dedicated lock-free worker runtime owned exclusively by the `pm-ai-remove` background thread.
#[derive(Default)]
pub struct AiRemoveWorker {
    runtime: AiRemoveRuntime,
    cached_rgb_key: Option<AiRemoveRgbKey>,
    cached_rgb: Option<RgbImage>,
    passerby_hits: Option<PasserbyHitMap>,
}

/// Visible person IDs in display space, sampled at the same resolution as the
/// selection overlay. Overlapping detection boxes alone do not identify a person.
pub struct PasserbyHitMap(GrayImage);

impl PasserbyHitMap {
    fn build(people: &[(ScoredPerson, GrayImage)], liquify: Option<&LiquifyState>) -> Option<Self> {
        let (w, h) = people.first()?.1.dimensions();
        let (ow, oh, _) = crop::overlay_scaled_dimensions(w, h);
        let mut hits = GrayImage::new(ow, oh);
        // Paint the nearest person last where two silhouettes overlap.
        let mut layers: Vec<_> = people.iter().collect();
        layers.sort_by(|(a, _), (b, _)| a.depth_score.total_cmp(&b.depth_score));
        for (person, mask) in layers {
            let id = u8::try_from(person.id + 1).ok()?;
            let [l, t, r, b] = person.bbox_norm;
            for y in (t * oh as f32) as u32..((b * oh as f32).ceil() as u32).min(oh) {
                let sy = (2 * y + 1) * h / (2 * oh);
                for x in (l * ow as f32) as u32..((r * ow as f32).ceil() as u32).min(ow) {
                    let sx = (2 * x + 1) * w / (2 * ow);
                    if mask.get_pixel(sx, sy)[0] > mask::MASK_BINARY_THRESHOLD {
                        hits.put_pixel(x, y, image::Luma([id]));
                    }
                }
            }
        }
        if let Some(warp) = liquify {
            hits = GrayImage::from_fn(ow, oh, |x, y| {
                let [u, v] = warp.map_display_to_repair([
                    (x as f32 + 0.5) / ow as f32, (y as f32 + 0.5) / oh as f32,
                ]);
                *hits.get_pixel(((u * ow as f32) as u32).min(ow - 1), ((v * oh as f32) as u32).min(oh - 1))
            });
        }
        Some(Self(hits))
    }

    /// Prefer the visible silhouette. Preserve the original smallest-box
    /// behavior for clicks on unmasked areas inside the displayed rectangles.
    pub fn pick(map: Option<&Self>, people: &[ScoredPerson], [x, y]: [f32; 2]) -> Option<usize> {
        let visible = map.and_then(|map| {
            let (w, h) = map.0.dimensions();
            let px = ((x * w as f32) as u32).min(w - 1);
            let py = ((y * h as f32) as u32).min(h - 1);
            (map.0.get_pixel(px, py)[0] as usize).checked_sub(1)
        });
        people.iter().filter(|p| {
            let [l, t, r, b] = p.bbox_norm;
            (l..=r).contains(&x) && (t..=b).contains(&y)
        }).min_by(|a, b| {
            let area = |p: &ScoredPerson| {
                let [l, t, r, b] = p.bbox_norm;
                (r - l) * (b - t)
            };
            (Some(b.id) == visible).cmp(&(Some(a.id) == visible))
                .then_with(|| area(a).total_cmp(&area(b)))
        }).map(|p| p.id)
    }
}

impl AiRemoveWorker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cached_rgb_key(&self) -> Option<&AiRemoveRgbKey> {
        self.cached_rgb_key.as_ref()
    }

    pub fn take_passerby_hit_map(&mut self) -> Option<PasserbyHitMap> {
        self.passerby_hits.take()
    }

    pub fn plan_hd_rois_for_request(
        &self,
        req: &AiRemoveRequest,
        w: u32,
        h: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Vec<[f32; 4]> {
        let Some((target, ids, dilate_px)) = req.needs_hd_rois() else {
            return Vec::new();
        };
        self.runtime
            .plan_hd_roi_rects(target, w, h, &ids, dilate_px, protect_mask)
    }

    pub fn reset_photo(&mut self) {
        self.runtime.reset_photo();
        self.passerby_hits = None;
        self.cached_rgb_key = None;
        self.cached_rgb = None;
    }

    pub fn unload_heavy_models(&mut self) {
        self.runtime.unload_heavy_models();
    }

    pub fn reset_all(&mut self) {
        self.runtime.reset_all();
        self.passerby_hits = None;
        self.cached_rgb_key = None;
        self.cached_rgb = None;
    }

    /// Execute a prepared AI removal operation completely lock-free while honoring `cancel`.
    pub fn execute(
        &mut self,
        prepared: PreparedAiRemove,
        cancel: &CancellationToken,
    ) -> Result<AiRemoveOutcome> {
        let check = || -> Result<()> { cancel.check() };
        check()?;
        self.passerby_hits = None;

        // Update or reuse the cached reference RGB frame strictly keyed by (photo, recipe, repair_rev, dims).
        if let Some(rgb) = prepared.reference_rgb {
            self.cached_rgb_key = Some(prepared.rgb_key.clone());
            self.cached_rgb = Some(rgb);
        }
        self.runtime
            .bind_photo(&prepared.photo_path, prepared.repair_rev);

        let (mw, mh) = prepared.mask_size;
        let liq = prepared.liquify.as_ref().filter(|l| l.is_active());
        let warp_overlay = |rgba: Option<image::RgbaImage>| {
            rgba.map(|img| overlay_rgba_to_frame(img, liq))
        };

        match prepared.request {
            AiRemoveRequest::ClearSelection => {
                self.runtime.clear_selection();
                Ok(AiRemoveOutcome {
                    overlay: None,
                    has_mask: false,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::CommitSession => {
                self.runtime.clear_selection();
                self.runtime.unload_heavy_models();
                Ok(AiRemoveOutcome {
                    overlay: None,
                    has_mask: false,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::ClearMask { target } => {
                self.runtime.clear_target_mask(target);
                Ok(AiRemoveOutcome {
                    overlay: None,
                    has_mask: false,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::BrushMaskStroke {
                target,
                points,
                radius,
                add,
                candidate_ids,
                dilate_px,
                ..
            } => {
                let mapped: Vec<[f32; 2]> = match liq {
                    Some(l) => points.iter().map(|&p| l.map_display_to_repair(p)).collect(),
                    None => points,
                };
                let (rgba, has_mask) = self.runtime.brush_mask_stroke_raw(
                    target,
                    mw,
                    mh,
                    &mapped,
                    radius,
                    add,
                    &candidate_ids,
                    dilate_px,
                    prepared.protect_mask.as_ref(),
                );
                Ok(AiRemoveOutcome {
                    overlay: warp_overlay(rgba),
                    has_mask,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::InvertMask {
                target,
                candidate_ids,
                dilate_px,
                ..
            } => {
                let (rgba, has_mask) = self.runtime.invert_mask_raw(
                    target,
                    mw,
                    mh,
                    &candidate_ids,
                    dilate_px,
                    prepared.protect_mask.as_ref(),
                );
                Ok(AiRemoveOutcome {
                    overlay: warp_overlay(rgba),
                    has_mask,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::PreviewMask {
                target,
                candidate_ids,
                dilate_px,
                ..
            } => {
                let (rgba, has_mask) = self.runtime.preview_mask_raw(
                    target,
                    mw,
                    mh,
                    &candidate_ids,
                    dilate_px,
                    prepared.protect_mask.as_ref(),
                );
                Ok(AiRemoveOutcome {
                    overlay: warp_overlay(rgba),
                    has_mask,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::PreviewPasserbySelection {
                candidate_ids,
                dilate_px,
            } => {
                let rgba = self
                    .runtime
                    .render_passerby_overlay_rgba(mw, mh, &candidate_ids, dilate_px);
                let has_mask = self.runtime.has_any_passerby_mask(&candidate_ids);
                Ok(AiRemoveOutcome {
                    overlay: warp_overlay(rgba),
                    has_mask,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::SegmentObject {
                points,
                box_norm,
                dilate_px,
                additive,
                ..
            } => {
                let models_dir = prepared.models_dir.as_deref().context("缺少模型目录")?;
                let rgb = self
                    .cached_rgb
                    .clone()
                    .filter(|_| self.cached_rgb_key.as_ref() == Some(&prepared.rgb_key))
                    .context("AI 消除参考底图不可用")?;
                let mapped_pts: Vec<Sam2Point> = match liq {
                    Some(l) => points
                        .iter()
                        .map(|p| {
                            let [x, y] = l.map_display_to_repair([p.x, p.y]);
                            Sam2Point {
                                x,
                                y,
                                positive: p.positive,
                            }
                        })
                        .collect(),
                    None => points,
                };
                let mapped_box = match (box_norm, liq) {
                    (Some(b), Some(l)) => Some(l.map_display_box_to_repair(b)),
                    (b, _) => b,
                };
                let (rgba, _bbox, iou, coverage) = self.runtime.segment_object_raw(
                    models_dir,
                    &prepared.photo_path,
                    prepared.repair_rev,
                    &rgb,
                    &mapped_pts,
                    mapped_box,
                    dilate_px,
                    prepared.protect_mask.as_ref(),
                    additive,
                    &check,
                )?;
                Ok(AiRemoveOutcome {
                    overlay: warp_overlay(rgba),
                    has_mask: coverage > 0.0,
                    object_iou: Some(iou),
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::EraseObject {
                dilate_px,
                feather_px,
                engine,
                outer_edge_optimize,
                subject_protect,
            } => {
                let models_dir = prepared.models_dir.as_deref();
                let rgb = self
                    .cached_rgb
                    .clone()
                    .filter(|_| self.cached_rgb_key.as_ref() == Some(&prepared.rgb_key))
                    .context("AI 消除参考底图不可用")?;
                let dir_ref = if engine == AiRemoveEngine::Deep {
                    models_dir.context("缺少模型目录")?
                } else {
                    models_dir.unwrap_or_else(|| Path::new("."))
                };
                let auto_shield = if prepared.protect_mask.is_none() {
                    prepared
                        .semantic_person_mask
                        .as_ref()
                        .filter(|person| self.runtime.object_mask_touches_non_target_person(person))
                } else {
                    None
                };
                let effective_protect = prepared.protect_mask.as_ref().or(auto_shield);
                let patches = self.runtime.erase_object_ex(
                    dir_ref,
                    &rgb,
                    effective_protect,
                    Some(dilate_px),
                    feather_px,
                    subject_protect == SubjectProtectMode::None || outer_edge_optimize,
                    engine.into(),
                    Some(prepared.source_crop),
                    &prepared.hd_rois,
                    &check,
                )?;
                self.cached_rgb_key = None;
                self.cached_rgb = None;
                Ok(AiRemoveOutcome {
                    overlay: None,
                    has_mask: false,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: Some(patches),
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::DetectPassersby { dilate_px } => {
                let models_dir = prepared.models_dir.as_deref().context("缺少模型目录")?;
                let rgb = self
                    .cached_rgb
                    .clone()
                    .filter(|_| self.cached_rgb_key.as_ref() == Some(&prepared.rgb_key))
                    .context("AI 祛路人参考底图不可用")?;
                let (mut candidates, rgba, depth_used) = self.runtime.detect_passersby_raw(
                    models_dir,
                    &prepared.photo_path,
                    prepared.repair_rev,
                    &rgb,
                    prepared.shared_models,
                    &prepared.norm_faces,
                    prepared.semantic_person_mask.as_ref(),
                    dilate_px,
                    &check,
                )?;
                // Project candidate bounding boxes into display space when manual Liquify is active
                // so the clickable boxes align with the displayed people on screen.
                self.passerby_hits = PasserbyHitMap::build(&self.runtime.last_passersby, liq);
                if let Some(l) = liq {
                    for c in &mut candidates {
                        c.bbox_norm = l.map_repair_box_to_display(c.bbox_norm);
                    }
                }
                let has_mask = candidates.iter().any(|c| c.is_passerby);
                Ok(AiRemoveOutcome {
                    overlay: warp_overlay(rgba),
                    has_mask,
                    object_iou: None,
                    candidates: Some(candidates),
                    depth_used: Some(depth_used),
                    patches_to_commit: None,
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::ErasePassersby {
                candidate_ids,
                dilate_px,
                feather_px,
            } => {
                let models_dir = prepared.models_dir.as_deref().context("缺少模型目录")?;
                let rgb = self
                    .cached_rgb
                    .clone()
                    .filter(|_| self.cached_rgb_key.as_ref() == Some(&prepared.rgb_key))
                    .context("AI 祛路人参考底图不可用")?;
                let patches = self.runtime.erase_passersby_ex(
                    models_dir,
                    &rgb,
                    &candidate_ids,
                    Some(dilate_px),
                    feather_px,
                    prepared.semantic_person_mask.as_ref(),
                    Some(prepared.source_crop),
                    &prepared.hd_rois,
                    &check,
                )?;
                self.cached_rgb_key = None;
                self.cached_rgb = None;
                Ok(AiRemoveOutcome {
                    overlay: None,
                    has_mask: false,
                    object_iou: None,
                    candidates: None,
                    depth_used: None,
                    patches_to_commit: Some(patches),
                    repair_cleared: false,
                })
            }
            AiRemoveRequest::EraseBackStroke { .. }
            | AiRemoveRequest::ClearAiPatches
            | AiRemoveRequest::ClearAllRepair => Ok(AiRemoveOutcome {
                overlay: None,
                has_mask: false,
                object_iou: None,
                candidates: None,
                depth_used: None,
                patches_to_commit: None,
                repair_cleared: false,
            }),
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
    depth: Option<DepthEstimator>,
    depth_binding: Option<[u8; 32]>,
    matting_refine: Option<MattingRefiner>,
    matting_refine_key: Option<(PathBuf, Option<std::time::SystemTime>)>,
    last_object_mask: Option<GrayImage>,
    object_mask_from_sam2: bool,
    last_passersby: Vec<(ScoredPerson, GrayImage)>,
    passerby_custom_add: Option<GrayImage>,
    passerby_custom_sub: Option<GrayImage>,
}

impl AiRemoveRuntime {
    pub fn bind_photo(&mut self, path: &Path, repair_rev: u64) {
        if !self
            .cached_photo_key
            .as_ref()
            .is_some_and(|(p, rev)| p == path && *rev == repair_rev)
        {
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

    /// Drop heavy ONNX sessions when VRAM is needed by other pipelines or on session exit.
    pub fn unload_heavy_models(&mut self) {
        self.lama = None;
        self.lama_binding = None;
        self.depth = None;
        self.depth_binding = None;
        self.matting_refine = None;
        self.matting_refine_key = None;
        self.sam2 = None;
        self.sam2_binding = None;
        self.sam2_emb = None;
    }

    /// Release all cached state and all ONNX Runtime sessions (used on `Session::close`).
    pub fn reset_all(&mut self) {
        self.reset_photo();
        self.unload_heavy_models();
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
        let lama = has("inpaint_lama");
        let sam2 = has("sam2_encoder") && has("sam2_decoder");
        let depth = has("depth_anything_v2");
        let person_detector = has("person_detector");
        serde_json::json!({
            "ready": lama && sam2,
            "lama": lama,
            "sam2": sam2,
            "depth": depth,
            "passerbyReady": lama && sam2 && person_detector,
        })
    }
}
