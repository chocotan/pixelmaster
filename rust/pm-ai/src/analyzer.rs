//! Reusable native photo analysis over an engine-decoded image.

use std::{path::{Path, PathBuf}, sync::Arc};

use anyhow::{Context, Result};
use crate::portrait_trace as trace;
use serde_json::json;

fn model_output<T>(kind: AnalysisModelKind, index: Option<usize>, result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if kind.strict() => Err(error).with_context(|| match index {
            Some(i) => format!("{} inference failed at ROI {i}", kind.id()),
            None => format!("{} inference failed", kind.id()),
        }),
        Err(error) => {
            node_cache::mark_current_node_fallback();
            trace::event("optional_failure", || json!({
                "model":kind.filename(), "index":index, "error":format!("{error:#}")
            }));
            Ok(None)
        }
    }
}

use crate::{
    analysis_models::{AnalysisModel, AnalysisModelKind, AnalysisModelProvider, DirectAnalysisModels},
    body_condition_v1::BodyConditionPrediction,
    body_parser,
    body_shaping_materials::{self, BodyShapingPersonMaterial},
    face_flow::FaceFlowField,
    pose::{self, PoseInstance},
    retouch::RetouchPatch,
    AIContext, Face,
};

use pm_render_contract::semantics::{Bank as SemanticBank, PERSON_SLOTS, DENSE_SLOTS};
type Slots = [i32; PERSON_SLOTS];
type Previews = [Option<Vec<u8>>; PERSON_SLOTS];
const ANALYSIS_MAX_EDGE: u32 = 2048;
pub const MODEL_REVISION: &str =
    "scrfd_2.5g+lm194-ext52-v2+dfine-s-obj2coco-040+rtmpose-m-body7-simcc+body-parsing-v5-or-clean30+segnext22-protected+eye-white-iris-v1+face-smooth-flow-v1+body-shaping-v1-three-conditions+scoped-feedback-bilinear-rgb8-v1+body-shaping-local-v1+body-condition-v1+no-face-sdk-profile0+scrfd-grid0-area-prominence+scrfd-dark-proxy-v1+pose-head-rescue-v1+lm194-primary-v1+face-slot-fallback+garment-roi-v6+foreground-rescue+fine-roi-v2-garment+owners50-roi1+clean30-bilinear-v1+pipeline-v65-clean-models+aux-eyelash-skin-excl-v1+fluency-hair-excl-v1+neck-ext-v3-arm-guard+fine-body-hair-owner-v1+synthetic-head-check-v1+aux-beard-roi-v1";

/// Analysis material scope: base person/face/clothes parsing vs full body-shaping materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum AnalysisScope {
    /// Person localization, poses, face/body/clothes parsing, landmarks, and face smooth flows.
    /// Does not load or run body-shaping models (`body_condition_v1`, `body_shaping_v1`,
    /// `body_shaping_local_v1`).
    Base,
    /// Full analysis including body-shaping materials.
    #[default]
    Full,
}

impl AnalysisScope {
    pub const fn includes_body_shaping(self) -> bool {
        matches!(self, Self::Full)
    }

    pub const fn satisfies(self, required: Self) -> bool {
        match (self, required) {
            (Self::Full, _) => true,
            (Self::Base, Self::Base) => true,
            (Self::Base, Self::Full) => false,
        }
    }
}

/// Complete native analysis payload for one decoded photo.
#[derive(Debug, Clone)]
pub struct PhotoAnalysis {
    /// Geometry metadata in source-image coordinates.
    pub context: AIContext,
    pub source_width: u32,
    pub source_height: u32,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub person_count: u32,
    /// Proxy-sized interleaved RGBA face semantics.
    pub face_mask_rgba: Option<Vec<u8>>,
    /// Validated through `bank()`: dense page or per-owner ROI directory.
    pub local_tone_bank: Option<Vec<u8>>,
    /// Proxy-space fine masks indexed by the same owner slots as `local_tone_bank`.
    pub fine_masks: body_parser::FineMaskSlots,
    /// Proxy-sized single-channel (`proxy_width * proxy_height`) head-wear mask derived solely
    /// from `FaceParser` `SOFT_HAT` (decoupled from body clothing).
    pub hat_mask: Option<Vec<u8>>,
    /// Cached source-relative ModelScope repair patches.
    pub retouch_patches: Vec<RetouchPatch>,
    /// Compatibility first page. Use slot_faces() and previews() for all owners.
    pub slot_faces: [i32; DENSE_SLOTS],
    pub person_previews: [Option<Vec<u8>>; DENSE_SLOTS],
    /// Cached per-face neural contour smoothing optical flow fields (`len() == context.faces.len()` or empty).
    pub face_smooth_flows: Vec<Option<FaceFlowField>>,
    /// Owned per-pose 0/1/2 raw fields, optional ordinary route and independent local masks.
    pub body_shaping_materials: Vec<BodyShapingPersonMaterial>,
}

impl PhotoAnalysis {
    pub fn bank(&self) -> Option<SemanticBank<'_>> {
        SemanticBank::new(self.local_tone_bank.as_deref()?, self.proxy_width as usize, self.proxy_height as usize)
    }
    pub fn slot_faces(&self) -> Slots {
        let mut out = [-1; PERSON_SLOTS];
        out[..DENSE_SLOTS].copy_from_slice(&self.slot_faces);
        out[DENSE_SLOTS..].copy_from_slice(&self.fine_masks.extra_faces);
        out
    }
    pub fn assign_face_slots(&mut self) -> Result<()> {
        anyhow::ensure!(self.context.faces.len() <= PERSON_SLOTS, "too many face owners");
        for (i, slot) in self.slot_faces.iter_mut().chain(&mut self.fine_masks.extra_faces).enumerate() {
            *slot = if i < self.context.faces.len() { i as i32 } else { -1 };
        }
        Ok(())
    }
    pub fn previews(&self) -> impl Iterator<Item=&Option<Vec<u8>>> {
        self.person_previews.iter().chain(&self.fine_masks.extra_previews)
    }
    pub fn owner_for_pose(&self, index: usize) -> Option<usize> {
        let pose = self.context.poses.get(index)?;
        if let Some(face) = pose.face_index {
            return self.slot_faces().iter().position(|&id| id == face as i32);
        }
        let slot = self.context.faces.len() + self.context.poses[..index].iter().filter(|p| p.face_index.is_none()).count();
        (slot < PERSON_SLOTS).then_some(slot)
    }
}

/// The borrowed source cannot change between Base and Full, even if their providers differ.
pub struct AnalysisInput<'a> {
    decoded: &'a pm_engine::DecodedImage,
    proxy: Option<image::RgbImage>,
}

impl<'a> AnalysisInput<'a> {
    pub fn new(decoded: &'a pm_engine::DecodedImage) -> Self {
        Self { decoded, proxy: None }
    }

    pub fn decoded(&self) -> &pm_engine::DecodedImage {
        self.decoded
    }
}

/// Analysis owns photo outputs; the injected provider owns model sessions.
pub struct NativePhotoAnalyzer {
    models_dir: PathBuf,
    provider: Arc<dyn AnalysisModelProvider>,
    node_cache: Option<(Arc<AnalysisNodeCache>, AnalysisNodeCacheContext)>,
}

macro_rules! with_model {
    ($analyzer:expr, $kind:ident, |$model:ident| $body:expr) => {
        $analyzer.with_model(AnalysisModelKind::$kind, |model| match model {
            AnalysisModel::$kind($model) => $body,
            _ => anyhow::bail!("analysis provider returned the wrong model kind"),
        })
    };
}

mod node_cache;
mod plan;
mod subjects;
pub use subjects::primary_subjects;
pub use node_cache::{
    mark_current_node_fallback, AnalysisNodeBlobStore, AnalysisNodeCache, AnalysisNodeCacheContext,
};
pub use plan::current_analysis_node;

impl NativePhotoAnalyzer {
    pub fn new(models_dir: impl Into<PathBuf>) -> Self {
        let directory = models_dir.into();
        Self::with_provider(directory.clone(), Arc::new(DirectAnalysisModels { directory, cpu: false }))
    }

    /// Keep every analysis model on the CPU, independently of GPU availability.
    pub fn new_cpu(models_dir: impl Into<PathBuf>) -> Self {
        let directory = models_dir.into();
        Self::with_provider(directory.clone(), Arc::new(DirectAnalysisModels { directory, cpu: true }))
    }

    pub fn with_provider(models_dir: impl Into<PathBuf>, provider: Arc<dyn AnalysisModelProvider>) -> Self {
        Self {
            models_dir: models_dir.into(),
            provider,
            node_cache: None,
        }
    }

    /// Attach a node-level result cache so individual analysis DAG ports reuse across
    /// unrelated model changes or single-branch invalidations.
    pub fn with_node_cache(
        mut self,
        cache: Arc<AnalysisNodeCache>,
        context: AnalysisNodeCacheContext,
    ) -> Self {
        self.node_cache = Some((cache, context));
        self
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Analyze one immutable decoded photo using the selected catalog's required bindings.
    pub fn analyze(&mut self, decoded: &pm_engine::DecodedImage) -> Result<PhotoAnalysis> {
        self.analyze_with_scope(decoded, AnalysisScope::Full)
    }

    /// Analyze one immutable decoded photo at the requested material scope.
    /// `AnalysisScope::Base` skips body-shaping models while preserving person, pose, face, and clothes parsing.
    pub fn analyze_with_scope(
        &mut self,
        decoded: &pm_engine::DecodedImage,
        scope: AnalysisScope,
    ) -> Result<PhotoAnalysis> {
        self.run_plan(&mut AnalysisInput::new(decoded), scope, None).map(|(a, _)| a)
    }

    /// Upgrade a base analysis only when the source pose boxes round-trip exactly.
    pub fn complete_body_shaping(
        &mut self,
        decoded: &pm_engine::DecodedImage,
        base: &PhotoAnalysis,
    ) -> Result<PhotoAnalysis> {
        self.run_plan(&mut AnalysisInput::new(decoded), AnalysisScope::Full, Some(base))
            .map(|(a, _)| a)
    }

    fn infer_cranial_landmarks(&self, proxy: &image::RgbImage, detected: &[Face]) -> Result<Vec<Face>> {
        let mut faces = detected.to_vec();
        with_model!(self, Landmark142, |stage1| {
            with_model!(self, LandmarkExt52, |stage2| {
                for (index, face) in faces.iter_mut().enumerate() {
                    let result = crate::landmark::Landmark194::infer_sessions(stage1, stage2, proxy, &face.bbox);
                    let kind = if AnalysisModelKind::LandmarkExt52.strict() {
                        AnalysisModelKind::LandmarkExt52
                    } else {
                        AnalysisModelKind::Landmark142
                    };
                    if let Some(out) = model_output(kind, Some(index), result.context("Landmark142+LandmarkExt52"))? {
                        face.landmarks = crate::anatomy::project_lm194_to_lm106(&out.landmarks_194);
                        face.landmarks_194 = Some(out.landmarks_194);
                        face.visibility_142 = Some(out.visibility_142);
                        face.pose_euler = Some(out.pose_euler);
                        face.regions = crate::derive_regions(face);
                    }
                }
                Ok(())
            })?;
            Ok(())
        })?;
        Ok(faces)
    }

    fn infer_face_smooth_flows(
        &self,
        proxy: &image::RgbImage,
        faces: &[Face],
        local_tone_bank: Option<&[u8]>,
        fine_masks: &body_parser::FineMaskSlots,
        slot_faces: Slots,
    ) -> Result<Vec<Option<FaceFlowField>>> {
        let pw = proxy.width() as usize;
        let ph = proxy.height() as usize;
        let bank = local_tone_bank.and_then(|b| SemanticBank::new(b, pw, ph));
        Ok(with_model!(self, FaceSmoothFlow, |model| {
            faces.iter().enumerate().map(|(i, face)| {
                let mask = bank.and_then(|b| {
                    let slot = slot_faces.iter().position(|&id| id == i as i32)?;
                    build_face_smooth_fg_mask(b, fine_masks, slot, pw, ph)
                });
                model_output(AnalysisModelKind::FaceSmoothFlow, Some(i), model.infer(proxy, face, mask.as_deref()))
            }).collect::<Result<Vec<_>>>()
        })?.unwrap_or_default())
    }

    // One writer owns the soft crops, face-slot fallback, fusion and final quantization.
    fn parse_bank(
        &self,
        proxy: &image::RgbImage,
        faces: &[Face],
        poses: &[PoseInstance],
        subjects: &subjects::Subjects,
        mut frame: Option<body_parser::PersonCrop>,
    ) -> Result<(Option<Vec<u8>>, Option<Vec<u8>>, body_parser::FineMaskSlots, Slots)> {
        let garments: Vec<_> = subjects.bodies.iter().zip(&subjects.garments)
            .map(|(body, garment)| (body.bbox, garment.bbox)).collect();
        let instances = with_model!(self, BodyParser, |model| model.parse_persons_soft(proxy, poses, faces, frame.take(), &garments))?;
        let mut instances = match instances {
            Some(instances) => instances,
            None if faces.is_empty() => return Ok((None, None, Default::default(), [-1; PERSON_SLOTS])),
            None => body_parser::ParsedPersons::empty(proxy.width(), proxy.height()),
        };
        self.apply_face_details(proxy, faces, &mut instances)?;
        let instances = instances.finish()?;
        Ok((Some(instances.local_tone_bank), instances.hat_mask, instances.fine_masks, instances.slot_face_indices))
    }

    fn with_model<T>(&self, kind: AnalysisModelKind, mut run: impl FnMut(&mut AnalysisModel) -> Result<T>) -> Result<Option<T>> {
        let mut result = None;
        self.provider.with_model(kind, &mut |model| {
            result = Some(run(model)?);
            Ok(())
        })?;
        if result.is_none() && crate::model_paths::ModelCatalogSnapshot::entered()
            .is_some_and(|c| c.binding(kind).is_some_and(|b| b.entry.required))
        {
            anyhow::bail!("required analysis provider skipped {}", kind.id());
        }
        Ok(result)
    }

    fn infer_body_conditions(
        &self,
        proxy: &image::RgbImage,
        faces: &[Face],
    ) -> Result<Vec<Option<BodyConditionPrediction>>> {
        if faces.is_empty() { return Ok(Vec::new()); }
        Ok(with_model!(self, BodyCondition, |model| {
            faces.iter().enumerate().map(|(face_index, face)| {
                model.infer(proxy, &face.kps).map(Some)
                    .with_context(|| format!("body condition face {face_index}"))
            }).collect()
        })?.unwrap_or_else(|| vec![None; faces.len()]))
    }

    fn infer_body_shaping_materials(
        &self,
        proxy: &image::RgbImage,
        poses: &[PoseInstance],
        face_conditions: &[Option<BodyConditionPrediction>],
    ) -> Result<Vec<BodyShapingPersonMaterial>> {
        anyhow::ensure!(poses.len() <= body_shaping_materials::MAX_PERSON_MATERIALS, "too many body shaping poses");
        let mut materials: Vec<_> = poses.iter().enumerate().map(|(pose_index, pose)| BodyShapingPersonMaterial {
            pose_index,
            source_bbox: pose.bbox,
            proxy_bbox: pose.bbox,
            // SDK's no-face pose producer uses type 0; this is a profile default, not an attribute prediction.
            normal_condition: match pose.face_index {
                None => Some(0),
                Some(index) => face_conditions.get(index).copied().flatten()
                    .map(BodyConditionPrediction::normal_condition),
            },
            base_fields: None,
            feedback_scopes: Vec::new(),
            local_mask: None,
        }).collect();
        body_shaping_materials::validate_materials(&materials, poses, proxy.width(), proxy.height(), proxy.width(), proxy.height())?;
        if poses.is_empty() {
            return Ok(materials);
        }
        with_model!(self, BodyShaping, |model| {
                for (material, pose) in materials.iter_mut().zip(poses) {
                    material.base_fields = Some([
                        model.infer(proxy, pose, 0).with_context(|| format!("body shaping pose {} condition 0", material.pose_index))?,
                        model.infer(proxy, pose, 1).with_context(|| format!("body shaping pose {} condition 1", material.pose_index))?,
                        model.infer(proxy, pose, 2).with_context(|| format!("body shaping pose {} condition 2", material.pose_index))?,
                    ]);
                }
                // Missing face-model routes remain unavailable; unassociated poses
                // use the explicitly documented SDK profile default. No pose is re-estimated.
                crate::body_shaping_scene::infer_feedback_scopes(proxy, poses, &mut materials,
                    |stage, pose, condition| model.infer(stage, pose, condition))?;
            Ok(())
        })?;
        with_model!(self, BodyShapingLocal, |model| {
                for (material, pose) in materials.iter_mut().zip(poses) {
                    material.local_mask = Some(model.infer(proxy, pose.bbox)
                        .with_context(|| format!("body shaping local pose {}", material.pose_index))?);
                }
            Ok(())
        })?;
        Ok(materials)
    }

    fn apply_face_details(
        &self,
        image: &image::RgbImage,
        faces: &[Face],
        instances: &mut body_parser::ParsedPersons,
    ) -> Result<()> {
        let body_slots = instances.slot_face_indices;
        let fill_len = faces.len().min(PERSON_SLOTS);
        fill_face_slots(&mut instances.slot_face_indices[..fill_len], faces.len());
        let parsed = with_model!(self, FaceParser, |parser| {
            if trace::active() {
                for i in 0..faces.len() {
                    if !instances.slot_face_indices.contains(&(i as i32)) {
                        face_slot(None, Some(i), "unassigned", None, None);
                    }
                }
            }
            for (slot, face_index) in instances.slot_face_indices.into_iter().enumerate() {
                let index = usize::try_from(face_index).ok();
                let Some(face) = index.and_then(|i| faces.get(i)) else {
                    face_slot(Some(slot), index, "empty", None, None);
                    continue;
                };
                let start = trace::timer();
                let mask = match parser.parse(image, &face.bbox) {
                    Ok(mask) => mask,
                    Err(error) => {
                        node_cache::mark_current_node_fallback();
                        face_slot(Some(slot), index, "parse_failed", start, Some(&error));
                        if AnalysisModelKind::FaceParser.strict() {
                            return Err(error).with_context(|| format!("face_parsing_segnext22 failed at slot {slot}, face {face_index}"));
                        }
                        continue;
                    }
                };
                trace::event("face_coverage", || {
                    use crate::parser::{AUX_BEARD, SOFT_ALL_FACE, SOFT_FACE_SKIN};
                    let pixels = |part: usize| mask.soft_parts.iter().filter(|p| p[part] >= 128).count();
                    json!({
                        "slot":slot, "face_index":face_index, "rect":mask.rect,
                        "width":mask.width, "height":mask.height,
                        "face_px_50":pixels(SOFT_ALL_FACE), "skin_px_50":pixels(SOFT_FACE_SKIN),
                        "beard_px_50":mask.aux_parts.as_ref().map(|parts| parts.iter().filter(|p| p[AUX_BEARD] >= 128).count()),
                    })
                });
                let set = instances.set_face_mask(slot, mask, body_slots[slot] == face_index);
                face_slot(Some(slot), index, if set.is_ok() { "valid" } else { "invalid_mask" }, start, set.as_ref().err());
                set?;
            }
            Ok(())
        })?;
        if parsed.is_none() && trace::active() {
            for i in 0..faces.len() {
                let slot = instances.slot_face_indices.iter().position(|&f| f == i as i32);
                face_slot(slot, Some(i), "not_loaded", None, None);
            }
        }
        Ok(())
    }
}

fn face_slot(slot: Option<usize>, face: Option<usize>, status: &str, start: Option<std::time::Instant>, error: Option<&anyhow::Error>) {
    trace::event("face_slot", || json!({
        "model":AnalysisModelKind::FaceParser.filename(), "slot":slot, "face_index":face,
        "valid":status == "valid", "status":status, "error":error.map(|e| format!("{e:#}")),
        "parse_and_set_ms":start.map(|t| trace::ms(Some(t)))
    }));
}

fn fill_face_slots(slots: &mut [i32], face_count: usize) {
    // Pose matching uses the full face list. Only empty slots need fallback faces.
    for i in 0..slots.len() {
        let face = slots[i];
        if face < 0 || face as usize >= face_count || slots[..i].contains(&face) {
            slots[i] = -1;
        }
    }
    for face in 0..face_count.min(PERSON_SLOTS) {
        if slots.contains(&(face as i32)) { continue; }
        let Some(slot) = slots.iter_mut().find(|slot| **slot < 0) else { break; };
        *slot = face as i32;
    }
}

#[cfg(test)]
fn native_retouch_patch(
    prediction: image::RgbImage,
    rect: [u32; 4],
    alpha: image::GrayImage,
) -> RetouchPatch {
    assert_eq!(prediction.dimensions(), (rect[2], rect[3]));
    let alpha = image::imageops::resize(
        &alpha,
        rect[2],
        rect[3],
        image::imageops::FilterType::Triangle,
    );
    let mut rgba = Vec::with_capacity(prediction.as_raw().len() / 3 * 4);
    for (rgb, a) in prediction.pixels().zip(alpha.pixels()) {
        rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], a[0]]);
    }
    RetouchPatch {
        source_rect: rect,
        rgba,
    }
}

static F16_SRGB_LUT: std::sync::LazyLock<Box<[f32]>> = std::sync::LazyLock::new(|| {
    (0..65536u32)
        .map(|bits| {
            let v = half::f16::from_bits(bits as u16).to_f32().clamp(0.0, 1.0);
            (pm_engine::linear_to_srgb(v) * 255.0).round()
        })
        .collect::<Vec<_>>()
        .into_boxed_slice()
});

static F16_DIRECT_LUT: std::sync::LazyLock<Box<[f32]>> = std::sync::LazyLock::new(|| {
    (0..65536u32)
        .map(|bits| (half::f16::from_bits(bits as u16).to_f32().clamp(0.0, 1.0) * 255.0).round())
        .collect::<Vec<_>>()
        .into_boxed_slice()
});

fn proxy_dimensions(source_width: u32, source_height: u32) -> Result<(u32, u32)> {
    anyhow::ensure!(
        source_width > 0 && source_height > 0,
        "analysis source dimensions must be non-zero"
    );
    let longest = source_width.max(source_height);
    Ok(if longest <= ANALYSIS_MAX_EDGE {
        (source_width, source_height)
    } else {
        (
            ((source_width as u64 * ANALYSIS_MAX_EDGE as u64 + longest as u64 / 2) / longest as u64)
                .max(1) as u32,
            ((source_height as u64 * ANALYSIS_MAX_EDGE as u64 + longest as u64 / 2)
                / longest as u64)
                .max(1) as u32,
        )
    })
}

fn slot_previews(
    proxy: &image::RgbImage,
    faces: &[Face],
    slot_faces: Slots,
) -> Previews {
    let mut previews = std::array::from_fn(|_| None);
    for (slot, face_index) in slot_faces.into_iter().enumerate() {
        let Ok(index) = usize::try_from(face_index) else {
            continue;
        };
        let Some(face) = faces.get(index) else {
            continue;
        };
        previews[slot] = face_preview_jpeg(proxy, face.bbox);
    }
    previews
}

fn face_preview_jpeg(proxy: &image::RgbImage, bbox: [f32; 4]) -> Option<Vec<u8>> {
    let width = proxy.width() as f32;
    let height = proxy.height() as f32;
    if width < 2.0 || height < 2.0 {
        return None;
    }
    let x1 = bbox[0].clamp(0.0, width - 1.0);
    let y1 = bbox[1].clamp(0.0, height - 1.0);
    let x2 = bbox[2].max(x1 + 1.0).clamp(1.0, width);
    let y2 = bbox[3].max(y1 + 1.0).clamp(1.0, height);
    let cx = (x1 + x2) * 0.5;
    let cy = (y1 + y2) * 0.5;
    let side = (x2 - x1).max(y2 - y1).max(8.0) * 1.15;
    let x0 = (cx - side * 0.5).clamp(0.0, width - 1.0).round() as u32;
    let y0 = (cy - side * 0.5).clamp(0.0, height - 1.0).round() as u32;
    let x1 = (cx + side * 0.5).clamp((x0 + 1) as f32, width).round() as u32;
    let y1 = (cy + side * 0.5).clamp((y0 + 1) as f32, height).round() as u32;
    let crop = image::imageops::crop_imm(proxy, x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
        .to_image();
    let thumb = image::imageops::thumbnail(&crop, 64, 64);
    let mut out = std::io::Cursor::new(Vec::new());
    thumb.write_to(&mut out, image::ImageFormat::Jpeg).ok()?;
    Some(out.into_inner())
}

/// Shared RGB8 proxy for the native analyzer and pose diagnostics.
pub fn analysis_proxy(decoded: &pm_engine::DecodedImage) -> Result<image::RgbImage> {
    let (source_width, source_height) = (decoded.width, decoded.height);
    let (width, height) = proxy_dimensions(source_width, source_height)?;
    let expected_bytes = (source_width as usize)
        .checked_mul(source_height as usize)
        .and_then(|pixels| pixels.checked_mul(8))
        .context("analysis source byte length overflow")?;
    anyhow::ensure!(
        decoded.pixels_f16.len() >= expected_bytes,
        "decoded pixel buffer is truncated"
    );
    let lut = if decoded.is_linear() { &*F16_SRGB_LUT } else { &*F16_DIRECT_LUT };
    Ok(crate::area_resize::resize_rgb8(
        (source_width, source_height), (width, height), |x, y| {
            let offset = (y * source_width as usize + x) * 8;
            let p = &decoded.pixels_f16[offset..offset + 6];
            std::array::from_fn(|c| lut[u16::from_le_bytes([p[c * 2], p[c * 2 + 1]]) as usize])
        },
    ))
}

#[derive(Debug, Clone, Copy)]
struct ProxyTransform {
    scale_x: f32,
    scale_y: f32,
    offset_x: f32,
    offset_y: f32,
}

impl ProxyTransform {
    fn new(source_width: u32, source_height: u32, proxy_width: u32, proxy_height: u32) -> Self {
        let axis = |source: u32, proxy: u32| {
            if proxy <= 1 {
                (0.0, source.saturating_sub(1) as f32 * 0.5)
            } else {
                (
                    source.saturating_sub(1) as f32 / proxy.saturating_sub(1) as f32,
                    0.0,
                )
            }
        };
        let (scale_x, offset_x) = axis(source_width, proxy_width);
        let (scale_y, offset_y) = axis(source_height, proxy_height);
        Self {
            scale_x,
            scale_y,
            offset_x,
            offset_y,
        }
    }

    fn source_x(self, value: f32) -> f32 {
        value * self.scale_x + self.offset_x
    }

    fn source_y(self, value: f32) -> f32 {
        value * self.scale_y + self.offset_y
    }

    fn face_to_source(self, face: &mut Face) {
        transform_bbox(&mut face.bbox, |x| self.source_x(x), |y| self.source_y(y));
        for point in &mut face.kps {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
        for point in &mut face.landmarks {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
        if let Some(pts194) = face.landmarks_194.as_mut() {
            for point in pts194 {
                point[0] = self.source_x(point[0]);
                point[1] = self.source_y(point[1]);
            }
        }
        if let Some(regions) = face.regions.as_mut() {
            regions.eye_l[0] = self.source_x(regions.eye_l[0]);
            regions.eye_l[1] = self.source_y(regions.eye_l[1]);
            regions.eye_l[2] *= self.scale_x;
            regions.eye_r[0] = self.source_x(regions.eye_r[0]);
            regions.eye_r[1] = self.source_y(regions.eye_r[1]);
            regions.eye_r[2] *= self.scale_x;
            regions.mouth[0] = self.source_x(regions.mouth[0]);
            regions.mouth[1] = self.source_y(regions.mouth[1]);
            regions.mouth[2] *= self.scale_x;
            regions.mouth[3] *= self.scale_y;
        }
    }

    fn pose_to_source(self, pose: &mut PoseInstance) {
        transform_bbox(&mut pose.bbox, |x| self.source_x(x), |y| self.source_y(y));
        for point in &mut pose.keypoints {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
    }

    fn exact_proxy_coord(source_val: f32, scale: f32, offset: f32) -> Option<f32> {
        if !source_val.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let est = (source_val - offset) / scale;
        if !est.is_finite() {
            return None;
        }
        for cand in [
            est,
            f32::from_bits(est.to_bits().wrapping_sub(1)),
            f32::from_bits(est.to_bits().wrapping_add(1)),
        ] {
            if cand.is_finite() && (cand * scale + offset) == source_val {
                return Some(cand);
            }
        }
        None
    }

    fn pose_to_proxy_exact(self, pose: &PoseInstance) -> Option<PoseInstance> {
        let mut out = pose.clone();
        out.bbox = [
            Self::exact_proxy_coord(pose.bbox[0], self.scale_x, self.offset_x)?,
            Self::exact_proxy_coord(pose.bbox[1], self.scale_y, self.offset_y)?,
            Self::exact_proxy_coord(pose.bbox[2], self.scale_x, self.offset_x)?,
            Self::exact_proxy_coord(pose.bbox[3], self.scale_y, self.offset_y)?,
        ];
        for point in &mut out.keypoints {
            point[0] = (point[0] - self.offset_x) / self.scale_x;
            point[1] = (point[1] - self.offset_y) / self.scale_y;
        }
        Some(out)
    }

    fn face_to_proxy(self, face: &Face) -> Face {
        let mut out = face.clone();
        let inv_x = |v: f32| (v - self.offset_x) / self.scale_x;
        let inv_y = |v: f32| (v - self.offset_y) / self.scale_y;
        transform_bbox(&mut out.bbox, inv_x, inv_y);
        for point in &mut out.kps {
            point[0] = inv_x(point[0]);
            point[1] = inv_y(point[1]);
        }
        out
    }
}

fn scale_body_shaping_materials(
    body_shaping_materials: &mut [BodyShapingPersonMaterial],
    poses: &[PoseInstance],
    transform: ProxyTransform,
    source_width: u32,
    source_height: u32,
) -> Result<()> {
    for (material, pose) in body_shaping_materials.iter_mut().zip(poses) {
        material.source_bbox = pose.bbox;
        for field in material
            .base_fields
            .iter_mut()
            .flatten()
            .chain(material.feedback_scopes.iter_mut().map(|feedback| &mut feedback.field))
        {
            field.scale_to_source(transform.scale_x, transform.scale_y)?;
        }
        if let Some(mask) = &mut material.local_mask {
            mask.scale_to_source(transform.scale_x, transform.scale_y)?;
            // Endpoint proxy scaling does not round proxy dimensions to source dimensions.
            mask.source_width = source_width;
            mask.source_height = source_height;
        }
    }
    Ok(())
}

fn transform_bbox(
    bbox: &mut [f32; 4],
    transform_x: impl Fn(f32) -> f32,
    transform_y: impl Fn(f32) -> f32,
) {
    bbox[0] = transform_x(bbox[0]);
    bbox[1] = transform_y(bbox[1]);
    bbox[2] = transform_x(bbox[2]);
    bbox[3] = transform_y(bbox[3]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FaceRegions;
    use pm_engine::{DecodedImage, ExifInfo, SourceEncoding};

    #[test]
    fn injected_provider_is_shared_across_photos_and_errors_are_not_optional_misses() {
        struct FakeProvider(std::sync::Mutex<Vec<AnalysisModelKind>>);
        impl AnalysisModelProvider for FakeProvider {
            fn with_model(&self, kind: AnalysisModelKind, _: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>) -> Result<()> {
                self.0.lock().unwrap().push(kind);
                anyhow::bail!("fake provider cancelled")
            }
        }
        let provider = Arc::new(FakeProvider(std::sync::Mutex::new(Vec::new())));
        let mut first = NativePhotoAnalyzer::with_provider("unused-models", provider.clone());
        let mut second = NativePhotoAnalyzer::with_provider("unused-models", provider.clone());
        assert!(Arc::ptr_eq(&first.provider, &second.provider));
        let image = decoded(2, 2, |_, _| [0.0, 0.0, 0.0, 1.0]);
        assert!(first.analyze(&image).unwrap_err().to_string().contains("fake provider cancelled"));
        assert!(second.analyze(&image).unwrap_err().to_string().contains("fake provider cancelled"));
        let error = first.with_model(AnalysisModelKind::Pose, |_| Ok(())).unwrap_err();
        assert!(error.to_string().contains("fake provider cancelled"));
        assert_eq!(*provider.0.lock().unwrap(), [AnalysisModelKind::Scrfd, AnalysisModelKind::Scrfd, AnalysisModelKind::Pose]);
    }

    #[test]
    fn new_body_candidates_are_optional_only_when_absent_and_errors_stay_visible() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/build/body_shaping_v1")
            .join(format!("pm-body-candidates-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        for kind in [AnalysisModelKind::BodyCondition, AnalysisModelKind::BodyShaping, AnalysisModelKind::BodyShapingLocal] {
            let filename = kind.filename();
            assert!(kind.resolve(&dir).unwrap().is_none());
            let path = dir.join(filename);
            std::fs::write(&path, b"").unwrap();
            assert!(kind.resolve(&dir).is_err());
            std::fs::remove_file(&path).unwrap();
            std::fs::create_dir(&path).unwrap();
            assert!(kind.resolve(&dir).is_err());
            std::fs::remove_dir(&path).unwrap();
            #[cfg(unix)] {
                std::os::unix::fs::symlink("missing-candidate.onnx", &path).unwrap();
                assert!(kind.resolve(&dir).is_err());
                std::fs::remove_file(path).unwrap();
            }
        }
        let analyzer = NativePhotoAnalyzer::new_cpu(&dir);
        let proxy = image::RgbImage::new(10, 8);
        assert!(analyzer.infer_body_conditions(&proxy, &[]).unwrap().is_empty());
        assert!(analyzer.infer_body_shaping_materials(&proxy, &[], &[]).unwrap().is_empty());
        let pose = PoseInstance {
            person_id: 0, instance_id: None, bbox: [1.0, 1.0, 8.0, 7.0], score: 1.0,
            keypoints: [[0.0; 3]; 17], face_index: None, reliability: 1.0,
        };
        let materials = analyzer.infer_body_shaping_materials(&proxy, &[pose.clone(), pose.clone()], &[]).unwrap();
        assert_eq!(materials.len(), 2);
        for (index, material) in materials.iter().enumerate() {
            assert_eq!(material.pose_index, index);
            assert_eq!(material.source_bbox, pose.bbox);
            assert_eq!(material.normal_condition, Some(0));
            assert!(material.base_fields.is_none() && material.feedback_scopes.is_empty() && material.local_mask.is_none());
        }
        let invalid = PoseInstance { bbox: [0.0; 4], ..pose };
        assert!(analyzer.infer_body_shaping_materials(&proxy, &[invalid], &[]).unwrap_err().to_string().contains("nonempty source bbox"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ordinary_routes_follow_faces_and_explicit_sdk_no_face_profile() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/build/body_shaping_v1")
            .join(format!("pm-body-route-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        let analyzer = NativePhotoAnalyzer::new_cpu(&dir);
        let proxy = image::RgbImage::new(10, 8);
        let face = Face {
            bbox: [1.0, 1.0, 8.0, 7.0], score: 1.0, kps: [[0.0; 2]; 5],
            landmarks: Vec::new(), landmarks_194: None, visibility_142: None, pose_euler: None,
            skin_tone: [0.0; 3], regions: None, person_id: None, instance_id: None,
        };
        assert_eq!(analyzer.infer_body_conditions(&proxy, &[face.clone(), face]).unwrap(), vec![None, None]);
        let predictions = [
            Some(BodyConditionPrediction::from_logits(&[1, 2], &[0.0, 1.0]).unwrap()),
            Some(BodyConditionPrediction::from_logits(&[1, 2], &[1.0, 0.0]).unwrap()),
            None,
            Some(BodyConditionPrediction::from_logits(&[1, 2], &[0.0, 0.0]).unwrap()),
        ];
        let poses: Vec<_> = [Some(1), None, Some(0), Some(2), Some(3), Some(99)].into_iter()
            .enumerate().map(|(index, face_index)| PoseInstance {
                person_id: index as u8, instance_id: None, bbox: [1.0, 1.0, 8.0, 7.0], score: 1.0,
                keypoints: [[0.0; 3]; 17], face_index, reliability: 1.0,
            }).collect();
        let materials = analyzer.infer_body_shaping_materials(&proxy, &poses, &predictions).unwrap();
        assert_eq!(materials.iter().map(|material| material.normal_condition).collect::<Vec<_>>(),
            vec![Some(1), Some(0), Some(0), None, Some(1), None]);
        assert!(materials.iter().all(|material| material.base_fields.is_none()
            && material.feedback_scopes.is_empty() && material.local_mask.is_none()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn native_patch_keeps_every_prediction_pixel_and_only_resizes_alpha() {
        let prediction = image::RgbImage::from_fn(137,139,|x,y| {
            image::Rgb([if (x+y)%2==0 {30} else {220},x as u8,y as u8])
        });
        let alpha=image::GrayImage::from_pixel(7,9,image::Luma([255]));
        let patch=native_retouch_patch(prediction.clone(),[17,19,137,139],alpha);
        for (rgba,rgb) in patch.rgba.chunks_exact(4).zip(prediction.pixels()) {
            assert_eq!(&rgba[..3],&rgb.0);
            assert_eq!(rgba[3],255);
        }
        assert_eq!(patch.source_rect,[17,19,137,139]);
    }

    #[test]
    fn face_semantics_fill_empty_slots_without_relabeling_existing_people() {
        for (mut slots, count, expected) in [
            ([-1;4], 3, [0,1,2,-1]),
            ([2,-1,-1,-1], 4, [2,0,1,3]),
            ([3,1,4,-1], 6, [3,1,4,0]),
            ([2,0,3,1], 4, [2,0,3,1]),
            ([2,2,99,-2], 3, [2,0,1,-1]),
            ([-1;4], 0, [-1;4]),
        ] {
            fill_face_slots(&mut slots, count);
            assert_eq!(slots, expected);
        }
    }

    fn decoded(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [f32; 4]) -> DecodedImage {
        let mut pixels_f16 = Vec::with_capacity(width as usize * height as usize * 8);
        for y in 0..height {
            for x in 0..width {
                for value in pixel(x, y) {
                    pixels_f16.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
                }
            }
        }
        DecodedImage {
            width,
            height,
            pixels_f16,
            encoding: SourceEncoding::GammaSrgb,
            as_shot_wb: None,
            format: "fixture".into(),
            exif: ExifInfo::default(),
            optical: None,
        }
    }

    #[test]
    fn proxy_dimensions_bound_long_edge_without_upscaling() {
        assert_eq!(proxy_dimensions(6000, 4000).unwrap(), (2048, 1365));
        assert_eq!(proxy_dimensions(4000, 6000).unwrap(), (1365, 2048));
        assert_eq!(proxy_dimensions(640, 480).unwrap(), (640, 480));
        assert!(proxy_dimensions(0, 480).is_err());
    }

    #[test]
    fn proxy_sampling_covers_endpoints_and_blends_interior() {
        let image = decoded(8193, 1, |x, _| {
            let value = x as f32 / 8192.0;
            [value, value, value, 1.0]
        });
        let proxy = analysis_proxy(&image).unwrap();
        assert_eq!(proxy.dimensions(), (2048, 1));
        assert_eq!(proxy.get_pixel(0, 0).0, [0, 0, 0]);
        assert_eq!(proxy.get_pixel(2047, 0).0, [255, 255, 255]);
        let middle = proxy.get_pixel(1024, 0).0[0];
        assert!((127..=129).contains(&middle));
    }

    #[test]
    fn proxy_transform_maps_geometry_to_source_extent() {
        let transform = ProxyTransform::new(4001, 2001, 1001, 501);
        let mut face = Face {
            bbox: [0.0, 0.0, 1000.0, 500.0],
            score: 1.0,
            kps: [[250.0, 125.0]; 5],
            landmarks: vec![[750.0, 375.0]],
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.0; 3],
            regions: Some(FaceRegions {
                eye_l: [250.0, 125.0, 10.0],
                eye_r: [750.0, 125.0, 10.0],
                mouth: [500.0, 375.0, 20.0, 10.0],
            }),
            person_id: None,
            instance_id: None,
        };
        transform.face_to_source(&mut face);
        assert_eq!(face.bbox, [0.0, 0.0, 4000.0, 2000.0]);
        assert_eq!(face.kps[0], [1000.0, 500.0]);
        assert_eq!(face.landmarks[0], [3000.0, 1500.0]);
        let regions = face.regions.unwrap();
        assert_eq!(regions.eye_l, [1000.0, 500.0, 40.0]);
        assert_eq!(regions.mouth, [2000.0, 1500.0, 80.0, 40.0]);
    }

    #[test]
    fn face_preview_jpeg_returns_a_small_jpeg() {
        let proxy = image::RgbImage::from_pixel(32, 32, image::Rgb([40, 80, 120]));
        let bytes = super::face_preview_jpeg(&proxy, [4.0, 4.0, 20.0, 20.0]).unwrap();
        assert!(bytes.starts_with(&[0xFF, 0xD8]));
        assert!(bytes.len() > 32);
    }

    #[test]
    fn face_smooth_fg_mask_excludes_hair_clothes_and_hands_while_preserving_face_and_neck() {
        use body_parser::LocalToneSemantic as Sem;
        use pm_render_contract::semantics::BANK_STRIDE;

        let (pw, ph) = (16usize, 16usize);
        let mut raw = vec![0u8; pw * ph * BANK_STRIDE];
        let set_px = |buf: &mut [u8], x: usize, y: usize, sem: Sem, val: u8| {
            buf[(y * pw + x) * BANK_STRIDE + sem as usize] = val;
        };

        // Bare cheek skin (x=4..8, y=4..10)
        for y in 4..10 {
            for x in 4..8 {
                set_px(&mut raw, x, y, Sem::WholePerson, 255);
                set_px(&mut raw, x, y, Sem::FaceSkin, 255);
                set_px(&mut raw, x, y, Sem::AllFace, 255);
            }
        }
        // Soft cheek-hair boundary at x=8, y=4..10
        for y in 4..10 {
            set_px(&mut raw, 8, y, Sem::WholePerson, 255);
            set_px(&mut raw, 8, y, Sem::FaceSkin, 128);
            set_px(&mut raw, 8, y, Sem::Hair, 127);
        }
        // Hair framing cheek at x=9..14, y=4..10 (WholePerson=255, Hair=255, FaceSkin=0)
        for y in 4..10 {
            for x in 9..14 {
                set_px(&mut raw, x, y, Sem::WholePerson, 255);
                set_px(&mut raw, x, y, Sem::Hair, 255);
            }
        }
        // Neck below jaw (x=5..8, y=10..13)
        for y in 10..13 {
            for x in 5..8 {
                set_px(&mut raw, x, y, Sem::WholePerson, 255);
                set_px(&mut raw, x, y, Sem::NeckSkin, 255);
            }
        }
        // Collar / clothes (x=5..8, y=13..15)
        for y in 13..15 {
            for x in 5..8 {
                set_px(&mut raw, x, y, Sem::WholePerson, 255);
                set_px(&mut raw, x, y, Sem::Clothes, 255);
            }
        }

        let bank = SemanticBank::new(&raw, pw, ph).expect("valid dense bank");
        let fine_masks = body_parser::FineMaskSlots::default();
        let fg = super::build_face_smooth_fg_mask(bank, &fine_masks, 0, pw, ph)
            .expect("mask produced");

        // Cheek skin and neck remain at full foreground weight.
        assert_eq!(fg[6 * pw + 6], 255, "cheek skin must stay 255");
        assert_eq!(fg[11 * pw + 6], 255, "neck skin must stay 255");
        // Soft cheek-hair boundary keeps anti-aliased edge weight (~128).
        assert!(
            (126..=130).contains(&fg[6 * pw + 8]),
            "cheek-hair transition should be ~128, got {}",
            fg[6 * pw + 8]
        );
        // Framing hair and clothes must NOT inflate fg (so channel 3 exposes true jaw/cheek edge).
        assert_eq!(fg[6 * pw + 10], 0, "hair beside cheek must be excluded");
        assert_eq!(fg[6 * pw + 13], 0, "outer hair must be excluded");
        assert_eq!(fg[14 * pw + 6], 0, "clothes/collar must be excluded");
        assert_eq!(fg[1 * pw + 1], 0, "background must remain 0");
    }
}

/// Build the proxy-space foreground mask passed to `FaceSmoothFlow` (channel 3 of the 512² input).
///
/// Excludes hair, clothes, and hands from `WholePerson` while retaining face skin, facial parts
/// (`AllFace`), and neck skin (`NeckSkin`). Bare cheeks keep their exact outer silhouette, while
/// hair-framed cheeks expose the true cheek/jaw contour edge instead of the outer hair boundary.
fn build_face_smooth_fg_mask(
    bank: SemanticBank<'_>,
    fine_masks: &body_parser::FineMaskSlots,
    slot: usize,
    pw: usize,
    ph: usize,
) -> Option<Vec<u8>> {
    if slot >= bank.slots() {
        return None;
    }
    let [x0, y0, x1, y1] = bank.rect(slot);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let person_ch = body_parser::LocalToneSemantic::WholePerson as usize;
    let face_skin_ch = body_parser::LocalToneSemantic::FaceSkin as usize;
    let all_face_ch = body_parser::LocalToneSemantic::AllFace as usize;
    let neck_skin_ch = body_parser::LocalToneSemantic::NeckSkin as usize;
    let hair_ch = body_parser::LocalToneSemantic::Hair as usize;
    let clothes_ch = body_parser::LocalToneSemantic::Clothes as usize;

    let mut buf = vec![0u8; pw * ph];
    for y in y0..y1 {
        let row = y * pw;
        for x in x0..x1 {
            let cell = bank.slot(row + x, slot);
            let face_core = cell[face_skin_ch]
                .max(cell[all_face_ch])
                .max(cell[neck_skin_ch]);
            let non_face_occluder = cell[hair_ch].saturating_add(cell[clothes_ch]);
            let person_clean = cell[person_ch].saturating_sub(non_face_occluder);
            let mut fg = face_core.max(person_clean);
            if fg > 0 {
                // Exclude hands (from any person slot) so fingers resting on the
                // cheek never enter the contour-smoothing foreground mask.
                let mut hand = 0u8;
                for fm in fine_masks.iter().flatten() {
                    hand = hand
                        .max(fm.sample(x as u32, y as u32, body_parser::FineSemantic::LeftHand))
                        .max(fm.sample(x as u32, y as u32, body_parser::FineSemantic::RightHand));
                }
                if hand > 0 {
                    fg = ((fg as u32 * (255 - hand as u32)) / 255) as u8;
                }
            }
            buf[row + x] = fg;
        }
    }
    Some(buf)
}
