//! Reusable native photo analysis over an engine-decoded image.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::{
    body_parser::{self, BodyParser},
    face_flow::{BodySlimFlow, FaceFlowField, FaceSlimFlow, FaceSmoothFlow},
    landmark::Landmark106,
    matting::BiRefNetMatting,
    parser::FaceParser,
    pose::{self, PoseEstimator, PoseInstance},
    retouch::RetouchPatch,
    scrfd::Scrfd,
    AIContext, Face,
};

const ANALYSIS_MAX_EDGE: u32 = 2048;
const SCRFD_MODEL: &str = "scrfd_2.5g_bnkps.onnx";
const LANDMARK_MODEL: &str = "landmark_2d106.onnx";
const POSE_MODEL: &str = "yolov8n_pose.onnx";
const BODY_PARSER_MODEL: &str = "body_parsing_convnext29.onnx";
const MATTING_MODEL: &str = "birefnet_portrait.onnx";
const FACE_PARSER_MODEL: &str = "face_parsing_segnext22.onnx";
const FACE_SLIM_FLOW_MODEL: &str = "face_slim_flow.onnx";
const FACE_SMOOTH_FLOW_MODEL: &str = "face_smooth_flow.onnx";
const BODY_SLIM_FLOW_MODEL: &str = "body_slim_flow.onnx";
pub const MODEL_REVISION: &str =
    "scrfd_2.5g+lm106+yolov8n-pose17+body-parsing-convnext29-v2+birefnet-gate-v1+segnext22-protected+eye-white-iris-v1+face-slim-flow-v1+face-smooth-flow-v1+body-slim-flow-v1+scrfd-grid0+lm106-bbox-rgb+lm106-topology+face-slot-fallback+pipeline-v42";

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
}

enum OptionalModel<T> {
    Unloaded,
    Ready(T),
    Unavailable,
}

/// Lazily loaded native model set rooted at an explicit model directory.
pub struct NativePhotoAnalyzer {
    models_dir: PathBuf,
    cpu: bool,
    scrfd: Option<Scrfd>,
    landmark: OptionalModel<Landmark106>,
    pose: OptionalModel<PoseEstimator>,
    body_parser: OptionalModel<BodyParser>,
    matting: OptionalModel<BiRefNetMatting>,
    face_parser: OptionalModel<FaceParser>,
    face_flow: OptionalModel<FaceSlimFlow>,
    face_smooth_flow: OptionalModel<FaceSmoothFlow>,
    body_slim_flow: OptionalModel<BodySlimFlow>,
}

impl NativePhotoAnalyzer {
    pub fn new(models_dir: impl Into<PathBuf>) -> Self {
        Self {
            models_dir: models_dir.into(),
            cpu: false,
            scrfd: None,
            landmark: OptionalModel::Unloaded,
            pose: OptionalModel::Unloaded,
            body_parser: OptionalModel::Unloaded,
            matting: OptionalModel::Unloaded,
            face_parser: OptionalModel::Unloaded,
            face_flow: OptionalModel::Unloaded,
            face_smooth_flow: OptionalModel::Unloaded,
            body_slim_flow: OptionalModel::Unloaded,
        }
    }

    /// Keep every analysis model on the CPU, independently of GPU availability.
    pub fn new_cpu(models_dir: impl Into<PathBuf>) -> Self {
        Self { cpu: true, ..Self::new(models_dir) }
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Analyze one immutable decoded photo. SCRFD is required; all other models are optional.
    pub fn analyze(&mut self, decoded: &pm_engine::DecodedImage) -> Result<PhotoAnalysis> {
        let proxy = analysis_proxy(decoded)?;
        let (proxy_width, proxy_height) = proxy.dimensions();
        let transform =
            ProxyTransform::new(decoded.width, decoded.height, proxy_width, proxy_height);

        let mut faces = self.scrfd()?.detect(&proxy).context("run SCRFD")?;
        self.scrfd = None;
        // Single-pass YOLOv8n-Pose directly emits all COCO-17 person instances without
        // requiring an extra body segmentation pre-pass.
        let mut poses = self
            .pose()
            .and_then(|model| model.detect(&proxy).ok())
            .unwrap_or_default();
        pose::associate_faces(&mut faces, &mut poses);
        self.pose = OptionalModel::Unloaded;

        // The legacy RGBA face mask is intentionally absent. SegNeXt writes
        // authoritative face semantics directly into the persistent local bank.
        let face_mask_rgba = None;

        let mut slot_faces = [-1; 4];
        let mut instances = self
            .body_parser()
            .map(|model| model.parse_persons(&proxy, &poses, &faces));
        if instances.is_none() && !faces.is_empty() {
            let pixels = proxy_width as usize * proxy_height as usize;
            instances = Some(body_parser::BodyInstances {
                rgba: vec![0; pixels * 4], local_tone_bank: vec![0; pixels * body_parser::LOCAL_TONE_CHANNELS],
                slot_face_indices: [-1; 4], legacy: true,
            });
        }
        // Each stage produces owned CPU metadata/tensors. Its CUDA session is
        // no longer needed by following stages; release the arena before loading
        // the next model instead of adding every model's peak working set.
        self.body_parser = OptionalModel::Unloaded;
        if let Some(inst) = instances.as_mut() {
            if let Some(matting) = self.matting() {
                if let Ok(envelope) = matting.matte_to_size(&proxy, proxy_width, proxy_height) {
                    refine_tone_bank_safe(&mut inst.local_tone_bank, &envelope);
                }
            }
            self.matting = OptionalModel::Unloaded;
        }
        let (local_tone_bank, person_count) = instances
            .map(|mut instances| {
                self.apply_face_details(&proxy, &faces, &mut instances);
                slot_faces = instances.slot_face_indices;
                let person_count = slot_faces.iter().filter(|index| **index >= 0).count() as u32;
                (Some(instances.local_tone_bank), person_count)
            })
            .unwrap_or((None, 0));
        self.face_parser = OptionalModel::Unloaded;
        // All skin & portrait retouching is performed by PixelMaster's 41 dedicated ONNX models.
        let retouch_patches: Vec<RetouchPatch> = Vec::new();

        if let Some(model) = self.landmark() {
            for face in &mut faces {
                face.landmarks = model.infer(&proxy, &face.bbox).unwrap_or_default();
                face.regions = crate::derive_regions(face);
            }
        }
        self.landmark = OptionalModel::Unloaded;
        let mut face_flows: Vec<Option<FaceFlowField>> = if let Some(flow_model) = self.face_flow()
        {
            faces
                .iter()
                .map(|face| flow_model.infer(&proxy, face).ok())
                .collect()
        } else {
            Vec::new()
        };
        self.face_flow = OptionalModel::Unloaded;
        let mut face_smooth_flows: Vec<Option<FaceFlowField>> =
            if let Some(smooth_model) = self.face_smooth_flow() {
                let bank_ref = local_tone_bank.as_deref();
                let pixels = (proxy_width as usize) * (proxy_height as usize);
                faces
                    .iter()
                    .enumerate()
                    .map(|(face_idx, face)| {
                        let mask = bank_ref.map(|bank| {
                            extract_face_skin_plane(bank, pixels, slot_faces, face_idx)
                        });
                        smooth_model.infer(&proxy, face, mask.as_deref()).ok()
                    })
                    .collect()
            } else {
                Vec::new()
            };
        self.face_smooth_flow = OptionalModel::Unloaded;
        let mut body_slim_flows: Vec<Option<FaceFlowField>> =
            if let Some(body_model) = self.body_slim_flow() {
                let bank_ref = local_tone_bank.as_deref();
                let pixels = (proxy_width as usize) * (proxy_height as usize);
                poses
                    .iter()
                    .map(|pose| {
                        let mask = bank_ref.map(|bank| {
                            extract_person_plane(bank, pixels, slot_faces, pose.face_index)
                        });
                        body_model.infer(&proxy, pose, mask.as_deref()).ok()
                    })
                    .collect()
            } else {
                Vec::new()
            };
        self.body_slim_flow = OptionalModel::Unloaded;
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
        })
    }

    fn scrfd(&mut self) -> Result<&mut Scrfd> {
        if self.scrfd.is_none() {
            let path = crate::model_paths::resolve_model_file(&self.models_dir, SCRFD_MODEL);
            self.scrfd = Some(
                crate::model_manifest::verify_model_path(SCRFD_MODEL, &path)
                    .with_context(|| format!("verify required SCRFD model {}", path.display()))
                    .and_then(|_| {
                        if self.cpu {
                            Scrfd::new_cpu(&path.to_string_lossy())
                        } else {
                            Scrfd::new(&path.to_string_lossy())
                        }
                    })
                    .with_context(|| format!("load required SCRFD model {}", path.display()))?,
            );
        }
        Ok(self.scrfd.as_mut().expect("SCRFD initialized above"))
    }

    fn landmark(&mut self) -> Option<&mut Landmark106> {
        load_optional_model(
            &self.models_dir,
            LANDMARK_MODEL,
            &mut self.landmark,
            if self.cpu { Landmark106::new_cpu } else { Landmark106::new },
        )
    }

    fn pose(&mut self) -> Option<&mut PoseEstimator> {
        load_optional_model(
            &self.models_dir,
            POSE_MODEL,
            &mut self.pose,
            if self.cpu { PoseEstimator::new_cpu } else { PoseEstimator::new },
        )
    }

    fn body_parser(&mut self) -> Option<&mut BodyParser> {
        load_optional_model(
            &self.models_dir,
            BODY_PARSER_MODEL,
            &mut self.body_parser,
            if self.cpu { BodyParser::new_cpu } else { BodyParser::new },
        )
    }

    fn matting(&mut self) -> Option<&mut BiRefNetMatting> {
        load_optional_model(
            &self.models_dir,
            MATTING_MODEL,
            &mut self.matting,
            if self.cpu { BiRefNetMatting::new_cpu } else { BiRefNetMatting::new },
        )
    }

    fn face_parser(&mut self) -> Option<&mut FaceParser> {
        load_optional_model(
            &self.models_dir,
            FACE_PARSER_MODEL,
            &mut self.face_parser,
            if self.cpu { FaceParser::new_cpu } else { FaceParser::new },
        )
    }

    fn face_flow(&mut self) -> Option<&mut FaceSlimFlow> {
        load_optional_model(
            &self.models_dir,
            FACE_SLIM_FLOW_MODEL,
            &mut self.face_flow,
            if self.cpu { FaceSlimFlow::new_cpu } else { FaceSlimFlow::new },
        )
    }

    fn face_smooth_flow(&mut self) -> Option<&mut FaceSmoothFlow> {
        load_optional_model(
            &self.models_dir,
            FACE_SMOOTH_FLOW_MODEL,
            &mut self.face_smooth_flow,
            if self.cpu { FaceSmoothFlow::new_cpu } else { FaceSmoothFlow::new },
        )
    }

    fn body_slim_flow(&mut self) -> Option<&mut BodySlimFlow> {
        load_optional_model(
            &self.models_dir,
            BODY_SLIM_FLOW_MODEL,
            &mut self.body_slim_flow,
            if self.cpu { BodySlimFlow::new_cpu } else { BodySlimFlow::new },
        )
    }

    fn apply_face_details(
        &mut self,
        image: &image::RgbImage,
        faces: &[Face],
        instances: &mut body_parser::BodyInstances,
    ) {
        let Some(parser) = self.face_parser() else {
            instances.slot_face_indices = [-1; 4];
            return;
        };
        fill_face_slots(&mut instances.slot_face_indices, faces.len());
        for (slot, face_index) in instances.slot_face_indices.into_iter().enumerate() {
            let Some(face) = usize::try_from(face_index)
                .ok()
                .and_then(|index| faces.get(index))
            else {
                continue;
            };
            let Ok(mask) = parser.parse(image, &face.bbox) else {
                instances.slot_face_indices[slot] = -1;
                continue;
            };
            body_parser::compose_face_details(
                &mut instances.local_tone_bank,
                slot,
                image.width(),
                image.height(),
                &mask,
            );
        }
    }
}

fn fill_face_slots(slots: &mut [i32; 4], face_count: usize) {
    let mut assigned = [false; 8];
    for slot in slots.iter_mut() {
        if *slot >= 0 && (*slot as usize) < face_count.min(8) && !assigned[*slot as usize] {
            assigned[*slot as usize] = true;
        } else { *slot = -1; }
    }
    for face in 0..face_count.min(8) {
        if assigned[face] { continue; }
        let Some(slot) = slots.iter_mut().find(|slot| **slot < 0) else { break; };
        *slot = face as i32;
        assigned[face] = true;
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

fn load_optional_model<'a, T>(
    models_dir: &Path,
    filename: &str,
    slot: &'a mut OptionalModel<T>,
    load: impl FnOnce(&str) -> Result<T>,
) -> Option<&'a mut T> {
    if matches!(slot, OptionalModel::Unloaded) {
        let path = crate::model_paths::resolve_model_file(models_dir, filename);
        *slot = if path.is_file()
            && crate::model_manifest::verify_model_path(filename, &path).is_ok()
        {
            load(&path.to_string_lossy())
                .map(OptionalModel::Ready)
                .unwrap_or(OptionalModel::Unavailable)
        } else {
            OptionalModel::Unavailable
        };
    }
    match slot {
        OptionalModel::Ready(model) => Some(model),
        OptionalModel::Unloaded | OptionalModel::Unavailable => None,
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

/// Clip every foreground semantic to the matting-alpha person envelope and update
/// `Background` (slot 0, channel 11) so newly carved-out enclosed holes become pure background.
///
/// Safety guard for multi-person scenes: each active person slot is only gated when the
/// matting alpha covers at least 55% of that slot's foreground area, preventing a salient-
/// subject matting model from erasing secondary background people in group photos.
fn refine_tone_bank_safe(bank: &mut [u8], envelope: &[u8]) {
    const CHANNELS: usize = body_parser::LOCAL_TONE_CHANNELS;
    const SEMANTICS: usize = body_parser::LOCAL_TONE_SEMANTICS;
    const BG_IDX: usize = body_parser::LocalToneSemantic::Background as usize;

    let mut slot_total = [0u64; 4];
    let mut slot_covered = [0u64; 4];
    for (pixel, chunk) in bank.chunks_exact(CHANNELS).enumerate() {
        let covered = envelope[pixel] >= 64;
        for slot in 0..4 {
            if chunk[slot * SEMANTICS] >= 128 {
                slot_total[slot] += 1;
                if covered {
                    slot_covered[slot] += 1;
                }
            }
        }
    }
    let gate_slot: [bool; 4] = std::array::from_fn(|slot| {
        slot_total[slot] > 0 && slot_covered[slot] * 100 >= slot_total[slot] * 55
    });
    if !gate_slot.iter().any(|&g| g) {
        return;
    }

    for (pixel, chunk) in bank.chunks_exact_mut(CHANNELS).enumerate() {
        let boundary = envelope[pixel] as u16;
        let mut union_fg = 0u8;
        for slot in 0..4 {
            let base = slot * SEMANTICS;
            if gate_slot[slot] && chunk[base] > 0 {
                chunk[base] = ((chunk[base] as u16 * boundary + 127) / 255) as u8;
                for semantic in 1..SEMANTICS {
                    if semantic == BG_IDX {
                        continue;
                    }
                    chunk[base + semantic] =
                        ((chunk[base + semantic] as u16 * boundary + 127) / 255) as u8;
                }
            }
            union_fg = union_fg.max(chunk[base]);
        }
        // Keep slot 0 Background strictly complementary to the gated foreground union.
        chunk[BG_IDX] = 255u8.saturating_sub(union_fg);
    }
}

/// Legacy single-pixel helper retained for existing unit-test coverage.
#[cfg(test)]
fn refine_tone_bank(bank: &mut [u8], envelope: &[u8]) {
    const CHANNELS: usize = body_parser::LOCAL_TONE_CHANNELS;
    const SEMANTICS: usize = body_parser::LOCAL_TONE_SEMANTICS;
    const BG_IDX: usize = body_parser::LocalToneSemantic::Background as usize;
    for (pixel, chunk) in bank.chunks_exact_mut(CHANNELS).enumerate() {
        let boundary = envelope[pixel] as u16;
        let mut union_fg = 0u8;
        for slot in 0..4 {
            let base = slot * SEMANTICS;
            if chunk[base] == 0 {
                continue;
            }
            chunk[base] = envelope[pixel];
            for semantic in 1..SEMANTICS {
                if semantic == BG_IDX {
                    continue;
                }
                chunk[base + semantic] = ((chunk[base + semantic] as u16 * boundary) / 255) as u8;
            }
            union_fg = union_fg.max(chunk[base]);
        }
        chunk[BG_IDX] = 255u8.saturating_sub(union_fg);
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
    use crate::{body_parser::LocalToneSemantic, FaceRegions};
    use pm_engine::{DecodedImage, ExifInfo, SourceEncoding};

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

    #[test]
    fn person_envelope_clips_every_semantic_consistently() {
        let mut bank = vec![0u8; body_parser::LOCAL_TONE_CHANNELS];
        bank[LocalToneSemantic::WholePerson as usize] = 255;
        bank[LocalToneSemantic::Clothes as usize] = 255;
        bank[LocalToneSemantic::Hair as usize] = 255;
        refine_tone_bank(&mut bank, &[64]);
        assert_eq!(bank[LocalToneSemantic::WholePerson as usize], 64);
        assert_eq!(bank[LocalToneSemantic::Clothes as usize], 64);
        assert_eq!(bank[LocalToneSemantic::Hair as usize], 64);
        assert_eq!(bank[LocalToneSemantic::Background as usize], 191);
    }

    #[test]
    fn safe_matting_gate_carves_enclosed_holes_and_preserves_uncovered_slots() {
        let ch = body_parser::LOCAL_TONE_CHANNELS;
        let sem = body_parser::LOCAL_TONE_SEMANTICS;
        // 10 pixels: slot 0 covers pixels 0..8 (with pixel 7 being an enclosed arm-head hole
        // where envelope=0); slot 1 covers pixels 8..10 where envelope=0 (missed background person).
        let mut bank = vec![0u8; 10 * ch];
        for p in 0..8 {
            bank[p * ch + LocalToneSemantic::WholePerson as usize] = 255;
            bank[p * ch + LocalToneSemantic::Clothes as usize] = 255;
        }
        for p in 8..10 {
            bank[p * ch + sem + LocalToneSemantic::WholePerson as usize] = 255;
            bank[p * ch + sem + LocalToneSemantic::Clothes as usize] = 255;
        }
        let mut envelope = vec![255u8; 10];
        envelope[7] = 0; // enclosed V-sign hole
        envelope[8] = 0; // secondary person missed by salient matting
        envelope[9] = 0;
        refine_tone_bank_safe(&mut bank, &envelope);

        // Slot 0 pixel 0 stays intact foreground
        assert_eq!(bank[0 * ch + LocalToneSemantic::Clothes as usize], 255);
        assert_eq!(bank[0 * ch + LocalToneSemantic::Background as usize], 0);
        // Slot 0 pixel 7 (enclosed hole) is carved to pure background!
        assert_eq!(bank[7 * ch + LocalToneSemantic::WholePerson as usize], 0);
        assert_eq!(bank[7 * ch + LocalToneSemantic::Clothes as usize], 0);
        assert_eq!(bank[7 * ch + LocalToneSemantic::Background as usize], 255);
        // Slot 1 pixels 8..10 (0% overlap with envelope) are NOT erased!
        assert_eq!(bank[8 * ch + sem + LocalToneSemantic::WholePerson as usize], 255);
        assert_eq!(bank[8 * ch + sem + LocalToneSemantic::Clothes as usize], 255);
        assert_eq!(bank[8 * ch + LocalToneSemantic::Background as usize], 0);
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
