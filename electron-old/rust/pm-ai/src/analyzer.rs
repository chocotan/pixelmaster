//! Reusable native photo analysis over an engine-decoded image.

use std::{path::{Path, PathBuf}, sync::Arc};

use anyhow::{Context, Result};
use crate::portrait_trace as trace;
use serde_json::json;

fn optional<T>(kind: AnalysisModelKind, index: Option<usize>, result: Result<T>) -> Result<T> {
    result.inspect_err(|error| trace::event("optional_failure", || json!({
        "model":kind.filename(), "index":index, "error":format!("{error:#}")
    })))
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

const ANALYSIS_MAX_EDGE: u32 = 2048;
pub const MODEL_REVISION: &str =
    "scrfd_2.5g+lm106+lm194-ext52-v1+yolov8n-pose17+body-parsing-lite-v3-retouch-mask-v1+segnext22-protected+eye-white-iris-v1+face-slim-flow-v1+face-smooth-flow-v1+body-slim-flow-v1+body-shaping-v1-three-conditions+scoped-feedback-bilinear-rgb8-v1+body-shaping-local-v1+body-condition-v1+no-face-sdk-profile0+scrfd-grid0+lm106-bbox-rgb+lm106-topology+face-slot-fallback+pipeline-v51";

/// Analysis material scope: base person/face/clothes parsing vs full body-shaping materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum AnalysisScope {
    /// Person localization, poses, face/body/clothes parsing, landmarks, and face flows.
    /// Does not load or run body-shaping models (`body_condition_v1`, `body_shaping_v1`,
    /// `body_shaping_local_v1`, `body_slim_flow`).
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
    /// Proxy-sized interleaved person-major bank: 4 people x 17 semantics.
    pub local_tone_bank: Option<Vec<u8>>,
    /// Cached source-relative ModelScope repair patches.
    pub retouch_patches: Vec<RetouchPatch>,
    /// Person slot -> face index, -1 when the slot is unused.
    pub slot_faces: [i32; 4],
    /// 64px JPEG face crops for person slots 0..3.
    pub person_previews: [Option<Vec<u8>>; 4],
    /// Cached per-face neural dense optical flow fields (`len() == context.faces.len()` or empty).
    pub face_flows: Vec<Option<FaceFlowField>>,
    /// Cached per-face neural contour smoothing optical flow fields (`len() == context.faces.len()` or empty).
    pub face_smooth_flows: Vec<Option<FaceFlowField>>,
    /// Cached per-pose neural background-locked body slimming optical flow fields (`len() == context.poses.len()` or empty).
    pub body_slim_flows: Vec<Option<FaceFlowField>>,
    /// Owned per-pose 0/1/2 raw fields, optional ordinary route and independent local masks.
    pub body_shaping_materials: Vec<BodyShapingPersonMaterial>,
}

/// Analysis owns photo outputs; the injected provider owns model sessions.
pub struct NativePhotoAnalyzer {
    models_dir: PathBuf,
    provider: Arc<dyn AnalysisModelProvider>,
}

macro_rules! with_model {
    ($analyzer:expr, $kind:ident, |$model:ident| $body:expr) => {
        $analyzer.with_model(AnalysisModelKind::$kind, |model| match model {
            AnalysisModel::$kind($model) => $body,
            _ => anyhow::bail!("analysis provider returned the wrong model kind"),
        })
    };
}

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
        Self { models_dir: models_dir.into(), provider }
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Analyze one immutable decoded photo. SCRFD is required; all other models are optional.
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
        let proxy = analysis_proxy(decoded)?;
        let (proxy_width, proxy_height) = proxy.dimensions();
        let transform =
            ProxyTransform::new(decoded.width, decoded.height, proxy_width, proxy_height);

        let mut faces = with_model!(self, Scrfd, |model| model.detect(&proxy))?
            .context("required SCRFD model unavailable")?;
        let face_conditions = if scope.includes_body_shaping() {
            self.infer_body_conditions(&proxy, &faces)?
        } else {
            Vec::new()
        };
        // YOLO directly emits COCO-17 instances without a body segmentation pre-pass.
        let mut poses = with_model!(self, Pose, |model| Ok(optional(AnalysisModelKind::Pose, None, model.detect(&proxy)).unwrap_or_default()))?
            .unwrap_or_default();
        pose::associate_faces(&mut faces, &mut poses);

        // The legacy RGBA face mask is intentionally absent. SegNeXt writes
        // authoritative face semantics directly into the persistent local bank.
        let face_mask_rgba = None;

        let mut slot_faces = [-1; 4];
        let mut instances = with_model!(self, BodyParser, |model| model.parse_persons_soft(&proxy, &poses, &faces))?;
        if instances.is_none() && !faces.is_empty() {
            instances = Some(body_parser::ParsedPersons::empty(proxy_width, proxy_height));
        }
        let (local_tone_bank, person_count) = instances
            .map(|mut instances| -> Result<_> {
                self.apply_face_details(&proxy, &faces, &mut instances)?;
                let instances = instances.finish()?;
                slot_faces = instances.slot_face_indices;
                let person_count = slot_faces.iter().filter(|index| **index >= 0).count() as u32;
                Ok((Some(instances.local_tone_bank), person_count))
            })
            .transpose()?
            .unwrap_or((None, 0));
        // All skin & portrait retouching is performed by PixelMaster's 41 dedicated ONNX models.
        let retouch_patches: Vec<RetouchPatch> = Vec::new();

        with_model!(self, Landmark, |model| {
            for (index, face) in faces.iter_mut().enumerate() {
                face.landmarks = optional(AnalysisModelKind::Landmark, Some(index), model.infer(&proxy, &face.bbox)).unwrap_or_default();
                face.regions = crate::derive_regions(face);
            }
            Ok(())
        })?;
        with_model!(self, Landmark142, |stage1| {
            with_model!(self, LandmarkExt52, |stage2| {
                for (index, face) in faces.iter_mut().enumerate() {
                    let result = crate::landmark::Landmark194::infer_sessions(stage1, stage2, &proxy, &face.bbox);
                    if let Ok(out) = result.inspect_err(|error| trace::event("optional_failure", || json!({
                        "model":"Landmark142+LandmarkExt52", "index":index, "error":format!("{error:#}")
                    }))) {
                        face.landmarks_194 = Some(out.landmarks_194);
                        face.pose_euler = Some(out.pose_euler);
                    }
                }
                Ok(())
            })?;
            Ok(())
        })?;
        let mut face_flows: Vec<Option<FaceFlowField>> = with_model!(self, FaceFlow, |flow_model| {
            Ok(faces.iter().enumerate().map(|(i, face)| {
                optional(AnalysisModelKind::FaceFlow, Some(i), flow_model.infer(&proxy, face)).ok()
            }).collect())
        })?.unwrap_or_default();
        let mut face_smooth_flows: Vec<Option<FaceFlowField>> =
            with_model!(self, FaceSmoothFlow, |smooth_model| {
                let bank_ref = local_tone_bank.as_deref();
                let pixels = (proxy_width as usize) * (proxy_height as usize);
                Ok(faces
                    .iter()
                    .enumerate()
                    .map(|(face_idx, face)| {
                        let mask = bank_ref.map(|bank| {
                            extract_face_skin_plane(bank, pixels, slot_faces, face_idx)
                        });
                        optional(AnalysisModelKind::FaceSmoothFlow, Some(face_idx), smooth_model.infer(&proxy, face, mask.as_deref())).ok()
                    })
                    .collect())
            })?.unwrap_or_default();
        let (mut body_slim_flows, mut body_shaping_materials) = if scope.includes_body_shaping() {
            let body_slim_flows = self.infer_body_slim_flows(
                &proxy,
                &poses,
                local_tone_bank.as_deref(),
                slot_faces,
            )?;
            let materials =
                self.infer_body_shaping_materials(&proxy, &poses, &face_conditions)?;
            (body_slim_flows, materials)
        } else {
            (Vec::new(), Vec::new())
        };
        let person_previews = slot_previews(&proxy, &faces, slot_faces);
        for face in &mut faces {
            transform.face_to_source(face);
        }
        for flow in face_flows.iter_mut().flatten() {
            flow.scale_to_source(transform.scale_x, transform.scale_y);
        }
        for flow in face_smooth_flows.iter_mut().flatten() {
            flow.scale_to_source(transform.scale_x, transform.scale_y);
        }
        for flow in body_slim_flows.iter_mut().flatten() {
            flow.scale_to_source(transform.scale_x, transform.scale_y);
        }
        for pose in &mut poses {
            transform.pose_to_source(pose);
        }
        scale_body_shaping_materials(
            &mut body_shaping_materials,
            &poses,
            transform,
            decoded.width,
            decoded.height,
        )?;
        body_shaping_materials::validate_materials(&body_shaping_materials, &poses, decoded.width, decoded.height, proxy_width, proxy_height)?;

        Ok(PhotoAnalysis {
            context: AIContext {
                faces,
                poses,
                model: MODEL_REVISION.into(),
                source_key: None,
                identity_ledger: Vec::new(),
            },
            source_width: decoded.width,
            source_height: decoded.height,
            proxy_width,
            proxy_height,
            person_count,
            face_mask_rgba,
            local_tone_bank,
            retouch_patches,
            slot_faces,
            person_previews,
            face_flows,
            face_smooth_flows,
            body_slim_flows,
            body_shaping_materials,
        })
    }

    /// Upgrade an existing base analysis with body-shaping materials without re-running base
    /// person/face/clothes parsing when proxy geometry recovers bit-exact pose boxes.
    pub fn complete_body_shaping(
        &mut self,
        decoded: &pm_engine::DecodedImage,
        base: &PhotoAnalysis,
    ) -> Result<PhotoAnalysis> {
        let proxy = analysis_proxy(decoded)?;
        let (proxy_width, proxy_height) = proxy.dimensions();
        if base.source_width != decoded.width
            || base.source_height != decoded.height
            || base.proxy_width != proxy_width
            || base.proxy_height != proxy_height
            || proxy_width <= 1
            || proxy_height <= 1
        {
            return self.analyze_with_scope(decoded, AnalysisScope::Full);
        }
        let transform =
            ProxyTransform::new(decoded.width, decoded.height, proxy_width, proxy_height);
        let Some(proxy_poses) = base
            .context
            .poses
            .iter()
            .map(|pose| transform.pose_to_proxy_exact(pose))
            .collect::<Option<Vec<_>>>()
        else {
            return self.analyze_with_scope(decoded, AnalysisScope::Full);
        };
        let proxy_faces: Vec<Face> = base
            .context
            .faces
            .iter()
            .map(|face| transform.face_to_proxy(face))
            .collect();

        let face_conditions = self.infer_body_conditions(&proxy, &proxy_faces)?;
        let mut body_slim_flows = self.infer_body_slim_flows(
            &proxy,
            &proxy_poses,
            base.local_tone_bank.as_deref(),
            base.slot_faces,
        )?;
        let mut body_shaping_materials =
            self.infer_body_shaping_materials(&proxy, &proxy_poses, &face_conditions)?;

        for flow in body_slim_flows.iter_mut().flatten() {
            flow.scale_to_source(transform.scale_x, transform.scale_y);
        }
        scale_body_shaping_materials(
            &mut body_shaping_materials,
            &base.context.poses,
            transform,
            decoded.width,
            decoded.height,
        )?;
        body_shaping_materials::validate_materials(
            &body_shaping_materials,
            &base.context.poses,
            decoded.width,
            decoded.height,
            proxy_width,
            proxy_height,
        )?;

        let mut upgraded = base.clone();
        upgraded.body_slim_flows = body_slim_flows;
        upgraded.body_shaping_materials = body_shaping_materials;
        Ok(upgraded)
    }

    fn infer_body_slim_flows(
        &mut self,
        proxy: &image::RgbImage,
        poses: &[PoseInstance],
        local_tone_bank: Option<&[u8]>,
        slot_faces: [i32; 4],
    ) -> Result<Vec<Option<FaceFlowField>>> {
        let (proxy_width, proxy_height) = proxy.dimensions();
        Ok(with_model!(self, BodySlimFlow, |body_model| {
            let pixels = (proxy_width as usize) * (proxy_height as usize);
            Ok(poses
                .iter()
                .enumerate()
                .map(|(pose_idx, pose)| {
                    let mask = local_tone_bank.map(|bank| {
                        extract_person_plane(bank, pixels, slot_faces, pose.face_index)
                    });
                    optional(
                        AnalysisModelKind::BodySlimFlow,
                        Some(pose_idx),
                        body_model.infer(proxy, pose, mask.as_deref()),
                    )
                    .ok()
                })
                .collect())
        })?
        .unwrap_or_default())
    }

    fn with_model<T>(&self, kind: AnalysisModelKind, mut run: impl FnMut(&mut AnalysisModel) -> Result<T>) -> Result<Option<T>> {
        let mut result = None;
        self.provider.with_model(kind, &mut |model| {
            result = Some(run(model)?);
            Ok(())
        })?;
        Ok(result)
    }

    fn infer_body_conditions(
        &mut self,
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
        &mut self,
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
        &mut self,
        image: &image::RgbImage,
        faces: &[Face],
        instances: &mut body_parser::ParsedPersons,
    ) -> Result<()> {
        let parsed = with_model!(self, FaceParser, |parser| {
            let body_slots = instances.slot_face_indices;
            fill_face_slots(&mut instances.slot_face_indices, faces.len());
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
                        instances.slot_face_indices[slot] = -1;
                        face_slot(Some(slot), index, "parse_failed", start, Some(&error));
                        continue;
                    }
                };
                trace::event("face_coverage", || {
                    use crate::parser::{SOFT_ALL_FACE, SOFT_FACE_SKIN};
                    let pixels = |part: usize| mask.soft_parts.iter().filter(|p| p[part] >= 128).count();
                    json!({
                        "slot":slot, "face_index":face_index, "rect":mask.rect,
                        "width":mask.width, "height":mask.height,
                        "face_px_50":pixels(SOFT_ALL_FACE), "skin_px_50":pixels(SOFT_FACE_SKIN),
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

fn fill_face_slots(slots: &mut [i32; 4], face_count: usize) {
    // Pose matching uses the full face list. Only empty slots need fallback faces.
    for i in 0..slots.len() {
        let face = slots[i];
        if face < 0 || face as usize >= face_count || slots[..i].contains(&face) {
            slots[i] = -1;
        }
    }
    for face in 0..face_count.min(8) {
        if slots.contains(&(face as i32)) { continue; }
        let Some(slot) = slots.iter_mut().find(|slot| **slot < 0) else { break; };
        *slot = face as i32;
    }
}

/// Extract a proxy-sized single-channel `FaceSkin` mask for `face_idx` from the
/// interleaved `local_tone_bank` (4 person slots × 17 semantics).
fn extract_face_skin_plane(
    bank: &[u8],
    pixels: usize,
    slot_faces: [i32; 4],
    face_idx: usize,
) -> Vec<u8> {
    const CHANNELS: usize = body_parser::LOCAL_TONE_CHANNELS;
    const SEMANTICS: usize = body_parser::LOCAL_TONE_SEMANTICS;
    const FACE_SKIN: usize = body_parser::LocalToneSemantic::FaceSkin as usize;
    let mut out = vec![0u8; pixels];
    if bank.len() < pixels * CHANNELS {
        return out;
    }
    let matched_slot = slot_faces
        .iter()
        .position(|&fi| fi >= 0 && fi as usize == face_idx);
    if let Some(slot) = matched_slot {
        let ch = slot * SEMANTICS + FACE_SKIN;
        for (dst, chunk) in out.iter_mut().zip(bank.chunks_exact(CHANNELS)) {
            *dst = chunk[ch];
        }
    } else {
        for (dst, chunk) in out.iter_mut().zip(bank.chunks_exact(CHANNELS)) {
            let mut v = 0u8;
            for slot in 0..4 {
                v = v.max(chunk[slot * SEMANTICS + FACE_SKIN]);
            }
            *dst = v;
        }
    }
    out
}

fn extract_person_plane(
    bank: &[u8],
    pixels: usize,
    slot_faces: [i32; 4],
    face_index: Option<usize>,
) -> Vec<u8> {
    const CHANNELS: usize = body_parser::LOCAL_TONE_CHANNELS;
    const SEMANTICS: usize = body_parser::LOCAL_TONE_SEMANTICS;
    const PERSON: usize = body_parser::LocalToneSemantic::WholePerson as usize;
    let mut out = vec![0u8; pixels];
    if bank.len() < pixels * CHANNELS {
        return out;
    }
    let matched_slot = face_index.and_then(|fi| {
        slot_faces
            .iter()
            .position(|&sf| sf >= 0 && sf as usize == fi)
    });
    if let Some(slot) = matched_slot {
        let ch = slot * SEMANTICS + PERSON;
        for (dst, chunk) in out.iter_mut().zip(bank.chunks_exact(CHANNELS)) {
            *dst = chunk[ch];
        }
    } else {
        for (dst, chunk) in out.iter_mut().zip(bank.chunks_exact(CHANNELS)) {
            let mut v = 0u8;
            for slot in 0..4 {
                v = v.max(chunk[slot * SEMANTICS + PERSON]);
            }
            *dst = v;
        }
    }
    out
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

static F16_SRGB_LUT: std::sync::LazyLock<[f32; 65536]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|bits| {
        let v = half::f16::from_bits(bits as u16).to_f32().clamp(0.0, 1.0);
        pm_engine::linear_to_srgb(v)
    })
});

static F16_DIRECT_LUT: std::sync::LazyLock<[f32; 65536]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|bits| half::f16::from_bits(bits as u16).to_f32().clamp(0.0, 1.0))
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
    slot_faces: [i32; 4],
) -> [Option<Vec<u8>>; 4] {
    let mut previews = [None, None, None, None];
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

fn analysis_proxy(decoded: &pm_engine::DecodedImage) -> Result<image::RgbImage> {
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
    let source_coordinate = |destination: u32, destination_len: u32, source_len: u32| {
        if destination_len <= 1 {
            source_len.saturating_sub(1) as f32 * 0.5
        } else {
            destination as f32 * source_len.saturating_sub(1) as f32
                / destination_len.saturating_sub(1) as f32
        }
    };
    let lut: &[f32; 65536] = if decoded.is_linear() {
        &*F16_SRGB_LUT
    } else {
        &*F16_DIRECT_LUT
    };
    let src_bytes = &decoded.pixels_f16;
    let src_w = source_width as usize;
    let dst_w = width as usize;
    let mut x0s = Vec::with_capacity(dst_w);
    let mut x1s = Vec::with_capacity(dst_w);
    let mut txs = Vec::with_capacity(dst_w);
    for x in 0..width {
        let sx = source_coordinate(x, width, source_width);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        x0s.push(x0 * 8);
        x1s.push(x1 * 8);
        txs.push(sx - x0 as f32);
    }
    let mut raw = vec![0u8; dst_w * height as usize * 3];
    for y in 0..height {
        let sy = source_coordinate(y, height, source_height);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(source_height as usize - 1);
        let ty = sy - y0 as f32;
        let ity = 1.0 - ty;
        let row0 = y0 * src_w * 8;
        let row1 = y1 * src_w * 8;
        let dst_row = y as usize * dst_w * 3;
        for x in 0..dst_w {
            let tx = txs[x];
            let itx = 1.0 - tx;
            let p00 = row0 + x0s[x];
            let p10 = row0 + x1s[x];
            let p01 = row1 + x0s[x];
            let p11 = row1 + x1s[x];
            let d = dst_row + x * 3;
            for c in 0..3 {
                let off = c * 2;
                let v00 = lut[u16::from_le_bytes([src_bytes[p00 + off], src_bytes[p00 + off + 1]]) as usize];
                let v10 = lut[u16::from_le_bytes([src_bytes[p10 + off], src_bytes[p10 + off + 1]]) as usize];
                let v01 = lut[u16::from_le_bytes([src_bytes[p01 + off], src_bytes[p01 + off + 1]]) as usize];
                let v11 = lut[u16::from_le_bytes([src_bytes[p11 + off], src_bytes[p11 + off + 1]]) as usize];
                let top = v00 * itx + v10 * tx;
                let bot = v01 * itx + v11 * tx;
                raw[d + c] = ((top * ity + bot * ty) * 255.0).round() as u8;
            }
        }
    }
    image::RgbImage::from_raw(width, height, raw).context("analysis proxy extent mismatch")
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
        let mut analyzer = NativePhotoAnalyzer::new_cpu(&dir);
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
        let mut analyzer = NativePhotoAnalyzer::new_cpu(&dir);
        let proxy = image::RgbImage::new(10, 8);
        let face = Face {
            bbox: [1.0, 1.0, 8.0, 7.0], score: 1.0, kps: [[0.0; 2]; 5],
            landmarks: Vec::new(), landmarks_194: None, pose_euler: None,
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
}
