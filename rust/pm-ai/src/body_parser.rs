//! Body parsing v5: named semantic29/task4 logits, calibrated soft masks and
//! exact letterbox inverse projection into owner ROIs.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;

pub use pm_render_contract::semantics::{FineSemantic, PERSON_SLOTS as LOCAL_TONE_PERSON_SLOTS,
    SEMANTICS_PER_SLOT as LOCAL_TONE_SEMANTICS, BANK_STRIDE as LOCAL_TONE_CHANNELS};
use pm_render_contract::semantics::{BankWriter, DENSE_SLOTS};

use crate::{anatomy::goliath29, pose::PoseInstance, Face};

mod clean;
pub use clean::CleanCrop;
mod contract;
mod executor;
mod garment;
mod instance_partition;
pub mod foreground;
use contract::{bilinear, OUTPUT_HW, PAD_RGB};
pub use contract::{Calibration, CropGeometry};

pub const MODEL_FILENAME: &str = "body_parser.onnx";
const INPUT_W: u32 = 768;
const INPUT_H: u32 = 1024;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const BACKGROUND_CHANNEL: usize = LocalToneSemantic::Background as usize;
const PERSON_BOX_PROB_THRESHOLD: f32 = 0.5;
const PERSON_ROI_MARGIN_RATIO: f64 = 0.08;
const SINGLE_PERSON_CROP_AREA_THRESHOLD: f64 = 0.35;
const SINGLE_PERSON_CROP_MIN_SIDE_PX: f64 = 16.0;
const MASK_BINARY_THRESHOLD: u8 = 128;
const CHAMFER_ORTHO_COST: u16 = 3;
const CHAMFER_DIAG_COST: u16 = 4;

pub use pm_render_contract::semantics::LocalToneSemantic;

#[derive(Debug)]
pub struct PersonCrop {
    pub rect: [u32; 4],
    pub classes: Vec<u8>,
    /// Raw class-major semantic logits, including letterbox padding.
    pub logits: Vec<f32>,
    pub task_logits: Vec<f32>,
    pub out_width: u32,
    pub out_height: u32,
    pub geometry: CropGeometry,
    pub calibration: Calibration,
}

pub struct BodyParser {
    session: Session,
    calibration: Option<Calibration>,
}

impl BodyParser {
    pub fn new(model_path: &str) -> Result<Self> {
        Self::check_filename(model_path)?;
        Self::from_session(crate::session::pm_session_strict_fp32(model_path, false)?)
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        Self::check_filename(model_path)?;
        Self::from_session(crate::session::pm_session_strict_fp32(model_path, true)?)
    }

    fn check_filename(path: &str) -> Result<()> {
        ensure!(Path::new(path).file_name().and_then(|s| s.to_str()) == Some(MODEL_FILENAME),
            "body parser requires {MODEL_FILENAME}; legacy body models are retired, not aliases for v5");
        Ok(())
    }

    pub(crate) fn from_session(session: Session) -> Result<Self> {
        let calibration = if session.inputs().first().is_some_and(|p| p.name() == "rgb_prior") {
            clean::validate(&session)?;
            None
        } else {
            Some(contract::read_contract(&session)?)
        };
        Ok(Self {
            session,
            calibration,
        })
    }

    pub(crate) fn session(&self) -> &Session { &self.session }

    /// Expand the person ROI by 8%, then letterbox without changing its aspect.
    pub fn parse_crop(&mut self, img: &RgbImage, bbox: [f32; 4]) -> Result<PersonCrop> {
        ensure!(
            img.width() > 0 && img.height() > 0,
            "body v5 image must be nonempty"
        );
        let rect = person_rect(bbox, img.width(), img.height())?;
        self.parse_rect(img, rect)
    }

    fn parse_rect(&mut self, img: &RgbImage, rect: [u32; 4]) -> Result<PersonCrop> {
        let calibration = self.calibration.context("Clean30 needs a person box and parse_clean_crop")?;
        let geometry = CropGeometry::new(rect[2] - rect[0], rect[3] - rect[1])?;
        let input = prepare_input(img, rect, geometry);
        let value = ort::value::Value::from_array(input)
            .map_err(|e| anyhow::anyhow!("body v5 input: {e:?}"))?;
        let (logits, task_logits) = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["rgb" => value],
            |e| anyhow::anyhow!("body v5 run: {e:?}"),
            |outputs| {
                ensure!(
                    outputs.len() == 2,
                    "body v5 requires both semantic_logits and task_logits"
                );
                let extract = |name: &str, channels: usize| -> Result<Vec<f32>> {
                    let value = outputs
                        .get(name)
                        .with_context(|| format!("body v5 missing {name}"))?;
                    let (shape, data) = value
                        .try_extract_tensor::<f32>()
                        .map_err(|e| anyhow::anyhow!("body v5 {name}: {e:?}"))?;
                    ensure!(
                        shape.iter().copied().eq([1, channels as i64, OUTPUT_HW[0] as i64, OUTPUT_HW[1] as i64]),
                        "body v5 {name} shape mismatch: {shape:?}"
                    );
                    ensure!(
                        data.iter().all(|v| v.is_finite()),
                        "body v5 {name} contains non-finite values"
                    );
                    Ok(data.to_vec())
                };
                Ok((
                    extract("semantic_logits", goliath29::NUM_CLASSES)?,
                    extract("task_logits", goliath29::TASK_LOGITS)?,
                ))
            },
        )?;
        let plane = (OUTPUT_HW[0] * OUTPUT_HW[1]) as usize;
        let classes = (0..plane)
            .map(|pixel| {
                (0..goliath29::NUM_CLASSES)
                    .max_by(|a, b| logits[a * plane + pixel].total_cmp(&logits[b * plane + pixel]))
                    .unwrap() as u8
            })
            .collect();
        Ok(PersonCrop {
            rect,
            classes,
            logits,
            task_logits,
            out_width: OUTPUT_HW[1],
            out_height: OUTPUT_HW[0],
            geometry,
            calibration,
        })
    }

    /// Foreground components are derived from calibrated Person, never argmax29.
    pub fn person_boxes(&mut self, img: &RgbImage) -> Result<Vec<[f32; 4]>> {
        self.parse_frame(img)?.component_boxes()
    }

    pub fn parse_frame(&mut self, img: &RgbImage) -> Result<PersonCrop> {
        self.parse_crop(img, [0.0, 0.0, img.width() as f32, img.height() as f32])
    }

    /// Standalone parsing; the analyzer defers quantization until face fusion.
    pub fn parse_persons(
        &mut self,
        img: &RgbImage,
        poses: &[PoseInstance],
        faces: &[Face],
    ) -> Result<BodyInstances> {
        self.parse_persons_soft(img, poses, faces, None, &[])?.finish()
    }

    pub(crate) fn parse_persons_soft(
        &mut self,
        img: &RgbImage,
        poses: &[PoseInstance],
        faces: &[Face],
        frame: Option<PersonCrop>,
        garments: &[([f32; 4], [f32; 4])],
    ) -> Result<ParsedPersons> {
        let (iw, ih) = img.dimensions();
        let mut parsed = ParsedPersons::empty(iw, ih);
        let mut selected: Vec<_> = poses
            .iter()
            .filter(|pose| {
                pose.face_index
                    .is_some_and(|i| i < faces.len() && faces[i].person_id == Some(pose.person_id))
            })
            .collect();
        selected.sort_by_key(|pose| pose.person_id);
        selected.dedup_by_key(|pose| pose.person_id);
        selected.sort_by_key(|pose| pose.face_index);
        let headless: Vec<_> = poses.iter().filter(|p| p.face_index.is_none()).collect();
        ensure!(faces.len() + headless.len() <= LOCAL_TONE_PERSON_SLOTS, "too many logical owners");
        parsed.legacy = selected.is_empty();
        if self.is_clean() {
            let matched = selected.into_iter().map(|p| (p.face_index.unwrap(), p));
            let others = headless.into_iter().enumerate().map(|(i, p)| (faces.len() + i, p));
            for (slot, pose) in matched.chain(others) {
                if let Some(face) = pose.face_index {
                    parsed.slot_face_indices[slot] = face as i32;
                    parsed.neck_owned[slot] = true;
                }
                parsed.clean[slot] = Some(self.parse_clean_crop(img, pose.bbox)?);
            }
            return Ok(parsed);
        }
        // Single-person photos with a full-sized subject parse the full frame once with zero
        // cropping loss. When a lone person occupies a small share of a scenic/wide frame (<35%
        // area), zoom into their D-FINE person ROI via `parse_slot_crop` (8% base margin +
        // 4-edge clipped-border expansion) so fine 29-class anatomy gets full model resolution.
        // When multiple faces exist, never assign a full-frame crop to a single matched pose
        // (which could belong to a small background passerby and steal the main subject's body).
        if faces.len() + headless.len() <= 1 {
            let single_pose = selected.first().copied().or_else(|| headless.first().copied());
            let small_single_roi = single_pose.and_then(|pose| {
                let garment_bbox = garments
                    .iter()
                    .find(|(body, _)| *body == pose.bbox)
                    .map_or(pose.bbox, |(_, garment)| *garment);
                (should_crop_single_person(pose.bbox, iw, ih)
                    && should_crop_single_person(garment_bbox, iw, ih))
                .then_some((pose, garment_bbox))
            });
            if let Some((pose, garment_bbox)) = small_single_roi {
                parsed.slot_anchors[0] = Some(instance_partition::SlotAnchor {
                    pose_bbox: Some(pose.bbox),
                    keypoints: Some(pose.keypoints),
                    face_bbox: pose.face_index.and_then(|i| faces.get(i)).map(|f| f.bbox),
                });
                self.parse_slot_crop(img, pose.bbox, garment_bbox, 0, &mut parsed)?;
            } else {
                parsed.crops[0] = Some(
                    frame
                        .filter(|c| c.rect == [0, 0, iw, ih])
                        .map(Ok)
                        .unwrap_or_else(|| self.parse_frame(img))?,
                );
            }
            if let Some(pose) = selected.first() {
                parsed.slot_face_indices[0] = pose.face_index.unwrap() as i32;
                parsed.neck_owned[0] = true;
            } else if faces.len() == 1 {
                parsed.slot_face_indices[0] = 0;
                parsed.neck_owned[0] = true;
            }
        } else {
            parsed.proxy_rgb = Some(instance_partition::ProxyRgb::from_image(img));
            for pose in selected {
                let slot = pose.face_index.unwrap();
                parsed.slot_face_indices[slot] = pose.face_index.unwrap() as i32;
                parsed.neck_owned[slot] = true;
                parsed.slot_anchors[slot] = Some(instance_partition::SlotAnchor {
                    pose_bbox: Some(pose.bbox),
                    keypoints: Some(pose.keypoints),
                    face_bbox: faces.get(slot).map(|f| f.bbox),
                });
                let garment_bbox = garments.iter().find(|(body, _)| *body == pose.bbox)
                    .map_or(pose.bbox, |(_, garment)| *garment);
                self.parse_slot_crop(img, pose.bbox, garment_bbox, slot, &mut parsed)?;
            }
            // Defense-in-depth: if any detected faces lacked a pose match, claim distinct
            // foreground components from body parsing rather than leaving those slots body-less.
            for (index, pose) in headless.iter().enumerate() {
                let slot = faces.len() + index;
                parsed.slot_anchors[slot] = Some(instance_partition::SlotAnchor {
                    pose_bbox: Some(pose.bbox),
                    keypoints: Some(pose.keypoints),
                    face_bbox: None,
                });
                let garment = garments.iter().find(|(body, _)| *body == pose.bbox)
                    .map_or(pose.bbox, |(_, garment)| *garment);
                self.parse_slot_crop(img, pose.bbox, garment, slot, &mut parsed)?;
            }
            if !faces.is_empty() {
                let unmatched: Vec<usize> = (0..faces.len())
                    .filter(|&fi| !parsed.slot_face_indices.contains(&(fi as i32)))
                    .collect();
                if !unmatched.is_empty() {
                    let boxes = match &frame {
                        Some(crop) => crop.component_boxes()?,
                        None => self.person_boxes(img)?,
                    };
                    let mut claimed_boxes = vec![false; boxes.len()];
                    for face_idx in unmatched {
                        let face = &faces[face_idx];
                        let fcx = 0.5 * (face.bbox[0] + face.bbox[2]);
                        let fcy = 0.5 * (face.bbox[1] + face.bbox[3]);
                        let matched_box = boxes.iter().enumerate().find(|(bi, bx)| {
                            if claimed_boxes[*bi] {
                                return false;
                            }
                            if !(fcx >= bx[0] && fcx <= bx[2] && fcy >= bx[1] && fcy <= bx[3]) {
                                return false;
                            }
                            // Do not claim a component that also encloses an already-assigned face.
                            !parsed.slot_face_indices.iter().any(|&assigned| {
                                usize::try_from(assigned).ok().and_then(|ai| faces.get(ai)).is_some_and(|af| {
                                    let acx = 0.5 * (af.bbox[0] + af.bbox[2]);
                                    let acy = 0.5 * (af.bbox[1] + af.bbox[3]);
                                    acx >= bx[0] && acx <= bx[2] && acy >= bx[1] && acy <= bx[3]
                                })
                            })
                        });
                        let fallback_box = if let Some((bi, &bx)) = matched_box {
                            claimed_boxes[bi] = true;
                            Some(bx)
                        } else {
                            // Touching-group fallback: synthesize a tight head-and-torso ROI
                            // around the unmatched face so `OwnershipMap` can partition the shared
                            // foreground component instead of leaving the face body-less.
                            let [l, t, r, b] = face.bbox;
                            let (dx, dy) = (0.7 * (r - l), b - t);
                            let synth = [
                                (l - dx).max(0.0),
                                (t - 0.4 * dy).max(0.0),
                                (r + dx).min(iw as f32),
                                (b + 3.0 * dy).min(ih as f32),
                            ];
                            (synth[2] - synth[0] >= 2.0 && synth[3] - synth[1] >= 2.0)
                                .then_some(synth)
                        };
                        if let Some(bx) = fallback_box {
                            let slot = face_idx;
                            parsed.slot_face_indices[slot] = face_idx as i32;
                            parsed.neck_owned[slot] = true;
                            parsed.slot_anchors[slot] = Some(instance_partition::SlotAnchor {
                                pose_bbox: Some(bx),
                                keypoints: None,
                                face_bbox: Some(face.bbox),
                            });
                            self.parse_slot_crop(img, bx, bx, slot, &mut parsed)?;
                        }
                    }
                        }
            }
        }
        Ok(parsed)
    }

    fn parse_slot_crop(
        &mut self,
        img: &RgbImage,
        bbox: [f32; 4],
        garment_bbox: [f32; 4],
        slot: usize,
        parsed: &mut ParsedPersons,
    ) -> Result<()> {
        let (iw, ih) = img.dimensions();
        let crop = self
            .parse_crop(img, bbox)
            .with_context(|| format!("parse body v5 person slot {slot}"))?;
        // A seated pose or wide dress/ballgown can extend past the pose bbox. Reparse once
        // on the expanded region when clothing or outstretched limbs cross a crop boundary.
        let bounds = person_rect(garment_bbox, iw, ih)?;
        let mut crossed = crop.clipped_edges(iw, ih)?;
        crossed.include(crop.rect, bounds);
        if crossed.any() {
            let wider = if bbox == garment_bbox {
                garment::expanded_rect(crop.rect, crossed, iw, ih)
            } else { bounds };
            if wider != crop.rect {
                crate::portrait_trace::event("garment_roi", || {
                    serde_json::json!({
                        "slot": slot,
                        "pose": bbox,
                        "before": crop.rect,
                        "after": wider,
                        "edges": { "left": crossed.left, "top": crossed.top, "right": crossed.right, "bottom": crossed.bottom },
                    })
                });
                let extra = self
                    .parse_rect(img, wider)
                    .with_context(|| format!("extend garment for person slot {slot}"))?;
                parsed.garments.push((slot, crossed, extra));
            }
        }
        parsed.crops[slot] = Some(crop);
        Ok(())
    }
}

/// Sparse per-owner metadata. The first page of face IDs/previews lives in
/// PhotoAnalysis for source compatibility with existing SDK clients.
#[derive(Debug, Clone)]
pub struct FineMaskSlots {
    pub masks: [Option<std::sync::Arc<FineMasks>>; LOCAL_TONE_PERSON_SLOTS],
    pub(crate) extra_faces: [i32; LOCAL_TONE_PERSON_SLOTS - DENSE_SLOTS],
    pub(crate) extra_previews: [Option<Vec<u8>>; LOCAL_TONE_PERSON_SLOTS - DENSE_SLOTS],
}
impl Default for FineMaskSlots {
    fn default() -> Self {
        Self { masks: std::array::from_fn(|_| None), extra_faces: [-1; LOCAL_TONE_PERSON_SLOTS - DENSE_SLOTS], extra_previews: std::array::from_fn(|_| None) }
    }
}
impl std::ops::Deref for FineMaskSlots {
    type Target = [Option<std::sync::Arc<FineMasks>>; LOCAL_TONE_PERSON_SLOTS];
    fn deref(&self) -> &Self::Target { &self.masks }
}

impl FineMaskSlots {
    /// Resolve once per owner. Face-only and historical slots have no
    /// independent hair evidence and must keep their existing fused mask.
    pub fn body_hair_owner(&self, slot: usize) -> Option<&FineMasks> {
        let mask = self.masks.get(slot)?.as_deref()?;
        let stride = mask.pixel_stride()?;
        let hair = FineSemantic::BodyHairOwner as usize;
        (stride > hair && mask.data.chunks_exact(stride).any(|p| p[hair] != 0))
            .then_some(mask)
    }
}

#[derive(Debug, Clone)]
pub struct FineMasks {
    /// Half-open image coordinates [x0, y0, x1, y1].
    pub rect: [u32; 4],
    /// Row-major ROI pixels, each interleaved in `FineSemantic` order.
    pub data: Vec<u8>,
}

impl FineMasks {
    /// SDK callers can supply a pre-BodyHairOwner ROI. Cache entries are
    /// revisioned and require the current layout on both read and write.
    #[inline]
    pub fn pixel_stride(&self) -> Option<usize> {
        let [x0, y0, x1, y1] = self.rect;
        let pixels = (x1.checked_sub(x0)? as usize).checked_mul(y1.checked_sub(y0)? as usize)?;
        let previous = FineSemantic::BodyHairOwner as usize;
        if pixels != 0 && pixels.checked_mul(FineSemantic::COUNT)? == self.data.len() {
            Some(FineSemantic::COUNT)
        } else if pixels != 0 && pixels.checked_mul(previous)? == self.data.len() {
            Some(previous)
        } else {
            None
        }
    }

    /// Sample image coordinates, returning zero outside the ROI or for a missing channel.
    #[inline]
    pub fn sample(&self, x: u32, y: u32, semantic: FineSemantic) -> u8 {
        let [x0, y0, x1, y1] = self.rect;
        if x < x0 || x >= x1 || y < y0 || y >= y1 {
            return 0;
        }
        let Some(stride) = self.pixel_stride() else { return 0 };
        if semantic as usize >= stride {
            return 0;
        }
        let pixel = (y - y0) as usize * (x1 - x0) as usize + (x - x0) as usize;
        self.data[pixel * stride + semantic as usize]
    }
}

#[derive(Debug, Clone)]
pub struct BodyInstances {
    pub rgba: Vec<u8>,
    pub local_tone_bank: Vec<u8>,
    pub fine_masks: FineMaskSlots,
    /// Proxy-sized single-channel (`width * height`) head-wear mask derived solely from
    /// `FaceParser` `SOFT_HAT` (decoupled from body clothing).
    pub hat_mask: Option<Vec<u8>>,
    pub slot_face_indices: [i32; LOCAL_TONE_PERSON_SLOTS],
    pub legacy: bool,
}

/// Retain only native logits and face outputs, not a full-resolution f32 bank.
pub(crate) struct ParsedPersons {
    width: u32,
    height: u32,
    crops: [Option<PersonCrop>; LOCAL_TONE_PERSON_SLOTS],
    clean: [Option<CleanCrop>; LOCAL_TONE_PERSON_SLOTS],
    garments: Vec<(usize, garment::ClippedEdges, PersonCrop)>,
    face_masks: [Option<crate::parser::FaceMask>; LOCAL_TONE_PERSON_SLOTS],
    slot_anchors: [Option<instance_partition::SlotAnchor>; LOCAL_TONE_PERSON_SLOTS],
    proxy_rgb: Option<instance_partition::ProxyRgb>,
    neck_owned: [bool; LOCAL_TONE_PERSON_SLOTS],
    pub slot_face_indices: [i32; LOCAL_TONE_PERSON_SLOTS],
    legacy: bool,
}

impl ParsedPersons {
    pub(crate) fn empty(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            crops: std::array::from_fn(|_| None),
            clean: std::array::from_fn(|_| None),
            garments: Vec::new(),
            face_masks: std::array::from_fn(|_| None),
            slot_anchors: std::array::from_fn(|_| None),
            proxy_rgb: None,
            neck_owned: [false; LOCAL_TONE_PERSON_SLOTS],
            slot_face_indices: [-1; LOCAL_TONE_PERSON_SLOTS],
            legacy: true,
        }
    }

    pub(crate) fn set_face_mask(
        &mut self,
        slot: usize,
        mask: crate::parser::FaceMask,
        same_body_owner: bool,
    ) -> Result<()> {
        ensure!(
            slot < LOCAL_TONE_PERSON_SLOTS
                && mask.width > 0
                && mask.height > 0
                && mask.rect[2] > 0
                && mask.rect[0]
                    .checked_add(mask.rect[2])
                    .is_some_and(|x| x <= self.width)
                && mask.rect[1]
                    .checked_add(mask.rect[2])
                    .is_some_and(|y| y <= self.height)
                && mask.soft_parts.len() == mask.width as usize * mask.height as usize,
            "invalid owned face mask for body v5 fusion"
        );
        self.neck_owned[slot] &= same_body_owner;
        if self.crops.iter().all(Option::is_none) && self.clean.iter().all(Option::is_none) {
            self.neck_owned[slot] = true;
        }
        self.face_masks[slot] = Some(mask);
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<BodyInstances> {
        ensure!(
            self.width > 0 && self.height > 0,
            "body v5 output must be nonempty"
        );
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .context("body v5 bank size overflow")?;
        let mut rects = [[0; 4]; LOCAL_TONE_PERSON_SLOTS];
        let mut owners = 0;
        for (slot, rect) in rects.iter_mut().enumerate() {
            let mut include = |r: [u32;4]| {
                if rect[2] == 0 { *rect = r; } else {
                    *rect = [rect[0].min(r[0]), rect[1].min(r[1]), rect[2].max(r[2]), rect[3].max(r[3])];
                }
            };
            if let Some(c) = &self.crops[slot] { include(c.rect); }
            if let Some(c) = &self.clean[slot] { include(c.rect); }
            if let Some(f) = &self.face_masks[slot] {
                let [x,y,w] = f.rect;
                include([x,y,x+w,y+w]);
            }
            if let Some((_,_,c)) = self.garments.iter().find(|(s,_,_)| *s == slot) { include(c.rect); }
            if rect[2] != 0 || self.slot_face_indices[slot] >= 0 { owners = slot + 1; }
        }
        let mut bank = BankWriter::new(self.width as usize, self.height as usize, &rects[..owners])
            .context("body semantic ROI budget exceeded")?;
        // Compatibility RGBA is the first page only; every owner has AllSkin in the bank.
        let mut rgba = vec![0; pixels * DENSE_SLOTS];
        let mut background = vec![1.0f32; pixels];
        let has_face_masks = self.face_masks.iter().any(Option::is_some);
        let mut hat_mask = if has_face_masks {
            vec![0u8; pixels]
        } else {
            Vec::new()
        };
        let mut fine_masks = FineMaskSlots::default();
        let mut remaining = 512usize << 20;
        let winners = clean::winners(&self.clean, self.width, pixels);
        let ownership = if self.crops.iter().flatten().count() >= 2 {
            instance_partition::OwnershipMap::build(
                self.width,
                self.height,
                self.proxy_rgb.as_ref(),
                &self.crops,
                &self.garments,
                &self.face_masks,
                &self.slot_anchors,
            )?
        } else {
            None
        };
        let ownership_ref = ownership.as_ref();
        for (slot, fine_mask) in fine_masks.masks.iter_mut().enumerate() {
            let crop = self.crops[slot].as_ref();
            let face = self.face_masks[slot].as_ref();
            let clean = self.clean[slot].as_ref();
            let mut rect = crop.map(|c| c.rect).or_else(|| clean.map(|c| c.rect)).or_else(|| {
                face.map(|f| {
                    [
                        f.rect[0],
                        f.rect[1],
                        f.rect[0] + f.rect[2],
                        f.rect[1] + f.rect[2],
                    ]
                })
            });
            if let (Some(r), Some(f)) = (&mut rect, face) {
                r[0] = r[0].min(f.rect[0]);
                r[1] = r[1].min(f.rect[1]);
                r[2] = r[2].max(f.rect[0] + f.rect[2]);
                r[3] = r[3].max(f.rect[1] + f.rect[2]);
            }
            let Some(rect @ [x0, y0, x1, y1]) = rect else {
                continue;
            };
            let len = ((x1 - x0) as usize)
                .checked_mul((y1 - y0) as usize)
                .and_then(|pixels| pixels.checked_mul(FineSemantic::COUNT))
                .context("body v5 fine mask size overflow")?;
            remaining = remaining.checked_sub(len).context("fine mask ROI budget exceeded")?;
            let mut data = Vec::with_capacity(len);
            let axes = crop
                .map(|c| -> Result<_> {
                    let xs = (0..c.rect[2] - c.rect[0])
                        .map(|x| {
                            c.geometry
                                .output_axis(x, c.rect[2] - c.rect[0], c.out_width, false)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let ys = (0..c.rect[3] - c.rect[1])
                        .map(|y| {
                            c.geometry
                                .output_axis(y, c.rect[3] - c.rect[1], c.out_height, true)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok((xs, ys))
                })
                .transpose()?;
            let rect_w = (x1 - x0) as usize;
            let neck_owned = self.neck_owned[slot];
            let width = self.width;
            let rows: Vec<(Vec<u8>, Vec<[u8; LOCAL_TONE_SEMANTICS]>, Vec<u8>, Vec<f32>)> = {
                use rayon::prelude::*;
                (y0..y1)
                    .into_par_iter()
                    .map(|y| -> Result<_> {
                        let mut row_fine = Vec::with_capacity(rect_w * FineSemantic::COUNT);
                        let mut row_slots = Vec::with_capacity(rect_w);
                        let mut row_hat = Vec::with_capacity(rect_w);
                        let mut row_bg = Vec::with_capacity(rect_w);
                        for x in x0..x1 {
                            let mut values = [0.0; LOCAL_TONE_SEMANTICS];
                            let mut fine = [0.0; FineSemantic::COUNT];
                            if let (Some(c), Some((xs, ys))) = (crop, axes.as_ref()) {
                                if x >= c.rect[0] && x < c.rect[2] && y >= c.rect[1] && y < c.rect[3] {
                                    values = sample_crop(
                                        c,
                                        xs[(x - c.rect[0]) as usize],
                                        ys[(y - c.rect[1]) as usize],
                                        &mut fine,
                                    )?;
                                    if let Some(own) = ownership_ref {
                                        let w = own.sample_weight(slot, x, y);
                                        if w <= 0.0 {
                                            values = [0.0; LOCAL_TONE_SEMANTICS];
                                            fine = [0.0; FineSemantic::COUNT];
                                        } else if w < 1.0 {
                                            for v in &mut values {
                                                *v *= w;
                                            }
                                            for v in &mut fine {
                                                *v *= w;
                                            }
                                        }
                                    }
                                }
                            }
                            let pixel = (y * width + x) as usize;
                            if let Some(c) = clean {
                                if winners.is_empty() || winners[pixel] == slot as u8 {
                                    values = c.sample(x, y, &mut fine);
                                }
                            }
                            // The subsequent face merge can raise both Hair and
                            // WholePerson from one prediction. Preserve the
                            // independent body evidence for hair dye.
                            let owner = values[LocalToneSemantic::WholePerson as usize];
                            let hair = values[LocalToneSemantic::Hair as usize];
                            fine[FineSemantic::BodyHairOwner as usize] = hair.min(owner) * owner;
                            let mut hat_q = 0u8;
                            if let Some(f) = face {
                                if x >= f.rect[0]
                                    && x < f.rect[0] + f.rect[2]
                                    && y >= f.rect[1]
                                    && y < f.rect[1] + f.rect[2]
                                {
                                    let mut parts = sample_face(f, x - f.rect[0], y - f.rect[1]);
                                    if let Some(own) = ownership_ref {
                                        let own_w = own.sample_weight(slot, x, y);
                                        if own_w < 1.0 {
                                            // On multi-person photos, gate peripheral FaceParser
                                            // channels (1.6x crop hair/hat/cloth/neck) by geodesic
                                            // ownership so cheek-to-cheek crops never bleed onto a
                                            // neighboring person while keeping own face interior intact.
                                            parts[crate::parser::SOFT_HAIR] *= own_w;
                                            parts[crate::parser::SOFT_HAT] *= own_w;
                                            parts[crate::parser::SOFT_CLOTH] *= own_w;
                                            parts[crate::parser::SOFT_NECK] *= own_w;
                                        }
                                    }
                                    hat_q = quantize(parts[crate::parser::SOFT_HAT]);
                                    if crop.is_none() {
                                        values[LocalToneSemantic::WholePerson as usize] = values[LocalToneSemantic::WholePerson as usize]
                                            .max(parts[crate::parser::SOFT_ALL_FACE])
                                            .max(parts[crate::parser::SOFT_NECK])
                                            .max(parts[crate::parser::SOFT_HAIR])
                                            .max(parts[crate::parser::SOFT_HAT]);
                                    } else {
                                        values[LocalToneSemantic::WholePerson as usize] =
                                            values[LocalToneSemantic::WholePerson as usize]
                                                .max(parts[crate::parser::SOFT_HAIR])
                                                .max(parts[crate::parser::SOFT_HAT]);
                                    }
                                    fine[FineSemantic::EyeGlasses as usize] = parts[crate::parser::SOFT_EYE_GLASSES]
                                        .min(values[LocalToneSemantic::WholePerson as usize]);
                                    merge_face(&mut values, parts, neck_owned);
                                }
                            }
                            finalize_pixel(&mut values)?;
                            let fine = fine.map(quantize);
                            let mut channels = values.map(quantize);
                            let neck = &mut channels[LocalToneSemantic::NeckSkin as usize];
                            if *neck != 0 {
                                *neck = (*neck).min(neck_visibility(&fine));
                            }
                            row_fine.extend_from_slice(&fine);
                            row_slots.push(channels);
                            row_hat.push(hat_q);
                            row_bg.push(1.0 - values[LocalToneSemantic::WholePerson as usize]);
                        }
                        Ok((row_fine, row_slots, row_hat, row_bg))
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            for (row_idx, (row_fine, row_slots, row_hat, row_bg)) in rows.into_iter().enumerate() {
                let y = y0 + row_idx as u32;
                data.extend_from_slice(&row_fine);
                for (dx, ((q_values, hat_q), bg_v)) in row_slots
                    .into_iter()
                    .zip(row_hat)
                    .zip(row_bg)
                    .enumerate()
                {
                    let x = x0 + dx as u32;
                    let pixel = (y * self.width + x) as usize;
                    if hat_q > 0 && hat_q > hat_mask[pixel] {
                        hat_mask[pixel] = hat_q;
                    }
                    let owner = bank.slot_mut(pixel, slot);
                    owner.copy_from_slice(&q_values);
                    if slot < DENSE_SLOTS {
                        rgba[pixel * DENSE_SLOTS + slot] = owner[LocalToneSemantic::AllSkin as usize];
                    }
                    background[pixel] = background[pixel].min(bg_v);
                }
            }
            if self.neck_owned[slot] {
                if let Some(f) = face {
                    extend_lower_neck_from_body_skin(&mut bank, self.width, slot, rect, f.rect, &data);
                }
            }
            *fine_mask = Some(FineMasks { rect, data }.into());
        }
        // All original person masks must be available before attributing extra clothing.
        for (slot, crossed, extra) in self.garments {
            let original = self.crops[slot].as_ref().context("missing garment owner")?;
            extra.extend_garment(
                slot,
                original.rect,
                crossed,
                self.width,
                ownership.as_ref(),
                &mut bank,
                &mut background,
            )?;
        }
        for (pixel, value) in background.into_iter().enumerate() {
            bank.set_background(pixel, quantize(value));
        }
        Ok(BodyInstances {
            rgba,
            local_tone_bank: bank.finish(),
            fine_masks,
            hat_mask: has_face_masks.then_some(hat_mask),
            slot_face_indices: self.slot_face_indices,
            legacy: self.legacy,
        })
    }
}

fn should_crop_single_person(bbox: [f32; 4], iw: u32, ih: u32) -> bool {
    if iw == 0 || ih == 0 || !bbox.iter().all(|v| v.is_finite()) || bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
        return false;
    }
    let fw = iw as f64;
    let fh = ih as f64;
    let x0 = (bbox[0] as f64).clamp(0.0, fw);
    let y0 = (bbox[1] as f64).clamp(0.0, fh);
    let x1 = (bbox[2] as f64).clamp(0.0, fw);
    let y1 = (bbox[3] as f64).clamp(0.0, fh);
    let bw = x1 - x0;
    let bh = y1 - y0;
    bw >= SINGLE_PERSON_CROP_MIN_SIDE_PX
        && bh >= SINGLE_PERSON_CROP_MIN_SIDE_PX
        && (bw * bh) / (fw * fh) < SINGLE_PERSON_CROP_AREA_THRESHOLD
}

fn person_rect(bbox: [f32; 4], iw: u32, ih: u32) -> Result<[u32; 4]> {
    ensure!(
        iw > 0
            && ih > 0
            && bbox.iter().all(|v| v.is_finite())
            && bbox[2] > bbox[0]
            && bbox[3] > bbox[1],
        "invalid body v5 person ROI"
    );
    let mx = (bbox[2] as f64 - bbox[0] as f64) * PERSON_ROI_MARGIN_RATIO;
    let my = (bbox[3] as f64 - bbox[1] as f64) * PERSON_ROI_MARGIN_RATIO;
    let rect = [
        (bbox[0] as f64 - mx).floor().clamp(0.0, iw as f64) as u32,
        (bbox[1] as f64 - my).floor().clamp(0.0, ih as f64) as u32,
        (bbox[2] as f64 + mx).ceil().clamp(0.0, iw as f64) as u32,
        (bbox[3] as f64 + my).ceil().clamp(0.0, ih as f64) as u32,
    ];
    ensure!(
        rect[0] < rect[2] && rect[1] < rect[3],
        "body v5 person ROI is outside the image"
    );
    Ok(rect)
}

fn resize_axis(pixel: u32, source: u32, destination: u32) -> (usize, usize, f32) {
    let q = (((pixel as f64 + 0.5) * source as f64 / destination as f64 - 0.5) as f32)
        .clamp(0.0, (source - 1) as f32);
    let first = q.floor() as usize;
    (
        first,
        (first + 1).min(source as usize - 1),
        q - first as f32,
    )
}

fn prepare_input(img: &RgbImage, rect: [u32; 4], geometry: CropGeometry) -> Array4<f32> {
    let mut input = Array4::from_shape_fn(
        (1, 3, INPUT_H as usize, INPUT_W as usize),
        |(_, c, _, _)| (PAD_RGB[c] as f32 / 255.0 - MEAN[c]) / STD[c],
    );
    let [rh, rw] = geometry.resized_hw;
    let [pl, pt, _, _] = geometry.pad_ltrb;
    let xs: Vec<_> = (0..rw)
        .map(|x| resize_axis(x, rect[2] - rect[0], rw))
        .collect();
    for y in 0..rh {
        let (y0, y1, ty) = resize_axis(y, rect[3] - rect[1], rh);
        for x in 0..rw {
            let (x0, x1, tx) = xs[x as usize];
            for c in 0..3 {
                let at =
                    |xx, yy| img.get_pixel(rect[0] + xx as u32, rect[1] + yy as u32).0[c] as f32;
                let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
                let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
                let rgb = (top + (bottom - top) * ty).round().clamp(0.0, 255.0);
                input[[0, c, (pt + y) as usize, (pl + x) as usize]] =
                    (rgb / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    input
}

fn sample_crop(
    crop: &PersonCrop,
    x: (usize, usize, f32),
    y: (usize, usize, f32),
    fine: &mut [f32; FineSemantic::COUNT],
) -> Result<[f32; LOCAL_TONE_SEMANTICS]> {
    let plane = crop.out_width as usize * crop.out_height as usize;
    ensure!(
        crop.logits.len() == goliath29::NUM_CLASSES * plane
            && crop.task_logits.len() == goliath29::TASK_LOGITS * plane,
        "body v5 crop is missing a logits head"
    );
    let sample = |data: &[f32], c| bilinear(data, crop.out_width as usize, plane, c, x, y);
    let mut result = [0.0; LOCAL_TONE_SEMANTICS];
    for (task, semantic) in [
        (goliath29::TASK_BODY_SKIN, LocalToneSemantic::BodySkin),
        (goliath29::TASK_CLOTHES, LocalToneSemantic::Clothes),
        (goliath29::TASK_HAIR, LocalToneSemantic::Hair),
        (goliath29::TASK_PERSON, LocalToneSemantic::WholePerson),
    ] {
        result[semantic as usize] = crop
            .calibration
            .probability(task, sample(&crop.task_logits, task))?;
    }
    let logits: [f32; goliath29::NUM_CLASSES] = std::array::from_fn(|c| sample(&crop.logits, c));
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "body v5 inverse semantic logits are not finite"
    );
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probs = logits.map(|v| (v - maximum).exp());
    let total: f32 = probs.iter().sum();
    let person = result[LocalToneSemantic::WholePerson as usize];
    for (channel, class) in fine.iter_mut().zip(goliath29::FINE_CLASSES) {
        *channel = (probs[class] / total).min(person);
    }
    let cloth = result[LocalToneSemantic::Clothes as usize];
    for (part, class) in [(FineSemantic::UpperCloth, goliath29::UPPER_CLOTH),
                          (FineSemantic::LowerCloth, goliath29::LOWER_CLOTH)] {
        fine[part as usize] = if logits[class] == maximum { cloth } else { 0.0 };
    }
    // Class 3 (goliath29::FACE_NECK) mixes face and neck; only the owned face parser may split it.
    result[LocalToneSemantic::Lips as usize] =
        (probs[goliath29::LOWER_LIP] + probs[goliath29::UPPER_LIP]) / total;
    result[LocalToneSemantic::Teeth as usize] =
        (probs[goliath29::LOWER_TEETH] + probs[goliath29::UPPER_TEETH]) / total;
    result[LocalToneSemantic::Mouth as usize] = probs[goliath29::MOUTH].iter().sum::<f32>() / total;
    result[LocalToneSemantic::OralCavity as usize] = probs[goliath29::ORAL_CAVITY] / total;
    Ok(result)
}

fn sample_face(face: &crate::parser::FaceMask, x: u32, y: u32) -> [f32; crate::parser::SOFT_PARTS] {
    let (x0, x1, tx) = resize_axis(x, face.width, face.rect[2]);
    let (y0, y1, ty) = resize_axis(y, face.height, face.rect[2]);
    std::array::from_fn(|part| {
        let at = |xx: usize, yy: usize| face.soft_parts[yy * face.width as usize + xx][part] as f32 / 255.0;
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        top + (bottom - top) * ty
    })
}

fn merge_face(
    values: &mut [f32; LOCAL_TONE_SEMANTICS],
    parts: [f32; crate::parser::SOFT_PARTS],
    neck_owned: bool,
) {
    use crate::parser::*;
    let necklace_guard = (parts[SOFT_NECKLACE] * 2.5).clamp(0.0, 1.0);
    let neck = if neck_owned {
        (parts[SOFT_NECK] * (1.0 - necklace_guard)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    values[LocalToneSemantic::BodySkin as usize] =
        values[LocalToneSemantic::BodySkin as usize].max(neck);
    for (semantic, value) in [
        (LocalToneSemantic::FaceSkin, parts[SOFT_FACE_SKIN]),
        (LocalToneSemantic::NeckSkin, neck),
        (LocalToneSemantic::Brows, parts[SOFT_BROWS]),
        // Sclera + iris partition the eye aperture: keep the parser's additive SOFT_EYES so the
        // limbal ring stays at full weight instead of dipping to max(0.5, 0.5).
        (LocalToneSemantic::Eyes, parts[SOFT_EYES]),
        (LocalToneSemantic::EyeWhite, parts[SOFT_EYE_WHITE]),
        (LocalToneSemantic::Iris, parts[SOFT_IRIS]),
        (LocalToneSemantic::Lips, parts[SOFT_LIPS]),
        (LocalToneSemantic::Teeth, parts[SOFT_TEETH]),
        (
            LocalToneSemantic::Mouth,
            parts[SOFT_LIPS]
                .max(parts[SOFT_MOUTH])
                .max(parts[SOFT_TEETH]),
        ),
        (LocalToneSemantic::AllFace, parts[SOFT_ALL_FACE]),
        (LocalToneSemantic::OralCavity, parts[SOFT_ORAL_CAVITY]),
    ] {
        values[semantic as usize] = value;
    }
    values[LocalToneSemantic::Hair as usize] =
        values[LocalToneSemantic::Hair as usize].max(parts[SOFT_HAIR]);
    // Hats/hard head-wear and face-crop collars belong to the clothes semantic.
    values[LocalToneSemantic::Clothes as usize] = values[LocalToneSemantic::Clothes as usize]
        .max(parts[SOFT_HAT])
        .max(parts[SOFT_CLOTH]);
}

/// The face parser has no hand class. Taper only NeckSkin to zero as the owner's
/// mutually exclusive hand and forearm probabilities reach a combined 50%.
/// Missing fine limb channels are zero and leave the mask unchanged.
fn neck_visibility(fine: &[u8]) -> u8 {
    use FineSemantic::{LeftHand, LeftLowArm, RightHand, RightLowArm};
    let arm = [LeftHand, LeftLowArm, RightHand, RightLowArm]
        .into_iter()
        .fold(0u8, |total, part| total.saturating_add(fine[part as usize]));
    255 - arm.saturating_mul(2)
}

/// Extend `NeckSkin` seamlessly below `face_rect` when `FaceParser`'s `1.6x` crop clips the lower
/// neck, using the 4-connected `BodySkin` component anchored at the cut edge (bounded to the
/// anatomical lower-neck / collarbone zone and excluding `Hair`, `Clothes`, and `AllFace`).
fn extend_lower_neck_from_body_skin(
    bank: &mut BankWriter,
    width: u32,
    slot: usize,
    slot_rect: [u32; 4],
    face_rect: [u32; 3],
    fine: &[u8],
) {
    let [x0, y0, x1, y1] = slot_rect;
    let y_bot = face_rect[1].saturating_add(face_rect[2]).min(y1);
    if y_bot >= y1 || y_bot <= y0 || face_rect[2] == 0 {
        return;
    }
    let fx0 = face_rect[0].max(x0);
    let fx1 = face_rect[0].saturating_add(face_rect[2]).min(x1);
    if fx1 <= fx0 {
        return;
    }
    let neck_ch = LocalToneSemantic::NeckSkin as usize;
    let body_ch = LocalToneSemantic::BodySkin as usize;
    let hair_ch = LocalToneSemantic::Hair as usize;
    let cloth_ch = LocalToneSemantic::Clothes as usize;
    let face_ch = LocalToneSemantic::AllFace as usize;
    let person_ch = LocalToneSemantic::WholePerson as usize;

    let seed_y0 = y_bot.saturating_sub(2).max(y0);
    let mut seed_xs = Vec::new();
    let (mut seed_min_x, mut seed_max_x) = (u32::MAX, 0u32);
    for x in fx0..fx1 {
        let mut hit = false;
        for y in seed_y0..y_bot {
            if bank.slot_mut((y * width + x) as usize, slot)[neck_ch] >= 64 {
                hit = true;
                break;
            }
        }
        if hit {
            seed_xs.push(x);
            seed_min_x = seed_min_x.min(x);
            seed_max_x = seed_max_x.max(x);
        }
    }
    if seed_xs.is_empty() {
        return;
    }

    let ext_h = ((face_rect[2] as f32 * 0.35).round() as u32).max(4);
    let max_y = y_bot.saturating_add(ext_h).min(y1);
    let pad_x = ((face_rect[2] as f32 * 0.08).round() as u32).max(4);
    let min_x = seed_min_x.saturating_sub(pad_x).max(x0);
    let max_x = seed_max_x.saturating_add(1 + pad_x).min(x1);
    if max_y <= y_bot || max_x <= min_x {
        return;
    }
    let bw = (max_x - min_x) as usize;
    let bh = (max_y - y_bot) as usize;
    let mut visited = vec![false; bw * bh];
    let mut queue = std::collections::VecDeque::new();

    // Stop flood fill at an occluding hand or forearm even though both count
    // as BodySkin. The fine channels use owner-local coordinates.
    let visibility = |x: u32, y: u32| {
        let i = ((y - y0) * (x1 - x0) + x - x0) as usize;
        neck_visibility(&fine[i * FineSemantic::COUNT..])
    };
    let is_eligible = |bank: &mut BankWriter, x: u32, y: u32| -> bool {
        let px = bank.slot_mut((y * width + x) as usize, slot);
        px[body_ch] >= 48 && px[cloth_ch] < 128 && px[hair_ch] < 128 && px[face_ch] < 64
            && visibility(x, y) > 0
    };

    for x in seed_xs {
        if x >= min_x && x < max_x && is_eligible(bank, x, y_bot) {
            let idx = (x - min_x) as usize;
            if !visited[idx] {
                visited[idx] = true;
                queue.push_back((x, y_bot));
            }
        }
    }

    let total_h = (max_y - y_bot).max(1) as f32;
    while let Some((x, y)) = queue.pop_front() {
        let dy = (y - y_bot) as f32;
        let taper = if dy <= total_h * 0.80 {
            1.0
        } else {
            (1.0 - (dy - total_h * 0.80) / (total_h * 0.20).max(1.0)).clamp(0.0, 1.0)
        };
        let px = bank.slot_mut((y * width + x) as usize, slot);
        let keep = (1.0 - px[hair_ch] as f32 / 255.0)
            * (1.0 - px[cloth_ch] as f32 / 255.0)
            * (1.0 - px[face_ch] as f32 / 255.0);
        let ext = ((px[body_ch] as f32 * taper * keep).round() as u8).min(px[person_ch]);
        px[neck_ch] = px[neck_ch].max(ext.min(visibility(x, y)));

        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx >= min_x && nx < max_x && ny >= y_bot && ny < max_y {
                let idx = (ny - y_bot) as usize * bw + (nx - min_x) as usize;
                if !visited[idx] && is_eligible(bank, nx, ny) {
                    visited[idx] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }
}

fn finalize_pixel(values: &mut [f32; LOCAL_TONE_SEMANTICS]) -> Result<()> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "body v5 final mask contains non-finite coverage"
    );
    let person = values[LocalToneSemantic::WholePerson as usize].clamp(0.0, 1.0);
    for value in values.iter_mut() {
        *value = value.clamp(0.0, person);
    }
    values[LocalToneSemantic::AllSkin as usize] = values[LocalToneSemantic::BodySkin as usize]
        .max(values[LocalToneSemantic::FaceSkin as usize])
        .min(person);
    Ok(())
}

fn quantize(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Compatibility overlay for callers with an already-quantized bank. The v5
/// analyzer uses ParsedPersons so it can fuse first and quantize only once.
pub fn compose_face_details(
    bank: &mut [u8],
    slot: usize,
    image_width: u32,
    image_height: u32,
    face: &crate::parser::FaceMask,
) {
    if slot >= LOCAL_TONE_PERSON_SLOTS
        || face.width == 0
        || face.height == 0
        || face.rect[2] == 0
        || pm_render_contract::semantics::Bank::new(bank, image_width as usize, image_height as usize).is_none()
        || face.soft_parts.len() != face.width as usize * face.height as usize
    {
        return;
    }
    for y in face.rect[1]..face.rect[1].saturating_add(face.rect[2]).min(image_height) {
        for x in face.rect[0]..face.rect[0].saturating_add(face.rect[2]).min(image_width) {
            let Some(base) = pm_render_contract::semantics::Bank::new(bank, image_width as usize, image_height as usize)
                .and_then(|view| view.offset((y * image_width + x) as usize, slot)) else { continue };
            let mut values = std::array::from_fn(|s| bank[base + s] as f32 / 255.0);
            merge_face(
                &mut values,
                sample_face(face, x - face.rect[0], y - face.rect[1]),
                true,
            );
            if finalize_pixel(&mut values).is_ok() {
                for (s, v) in values.into_iter().enumerate() {
                    if s != BACKGROUND_CHANNEL {
                        bank[base + s] = quantize(v);
                    }
                }
            }
        }
    }
}

// Kept for existing Rust callers; v5 task masks never pass through morphology.
fn chamfer_distance(
    mask: &[u8],
    width: usize,
    height: usize,
    seed_inside: bool,
    limit: u16,
) -> Vec<u16> {
    let mut distance = mask
        .iter()
        .map(|v| if (*v >= MASK_BINARY_THRESHOLD) == seed_inside { 0 } else { limit })
        .collect::<Vec<_>>();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let mut best = distance[index];
            if x > 0 {
                best = best.min(distance[index - 1].saturating_add(CHAMFER_ORTHO_COST));
            }
            if y > 0 {
                best = best.min(distance[index - width].saturating_add(CHAMFER_ORTHO_COST));
                if x > 0 {
                    best = best.min(distance[index - width - 1].saturating_add(CHAMFER_DIAG_COST));
                }
                if x + 1 < width {
                    best = best.min(distance[index - width + 1].saturating_add(CHAMFER_DIAG_COST));
                }
            }
            distance[index] = best;
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let index = y * width + x;
            let mut best = distance[index];
            if x + 1 < width {
                best = best.min(distance[index + 1].saturating_add(CHAMFER_ORTHO_COST));
            }
            if y + 1 < height {
                best = best.min(distance[index + width].saturating_add(CHAMFER_ORTHO_COST));
                if x > 0 {
                    best = best.min(distance[index + width - 1].saturating_add(CHAMFER_DIAG_COST));
                }
                if x + 1 < width {
                    best = best.min(distance[index + width + 1].saturating_add(CHAMFER_DIAG_COST));
                }
            }
            distance[index] = best;
        }
    }
    distance
}

pub fn feather_mask(
    mask: &[u8],
    width: usize,
    height: usize,
    outward: usize,
    inward: usize,
) -> Vec<u8> {
    if mask.len() != width * height || width == 0 || height == 0 || outward + inward == 0 {
        return mask.to_vec();
    }
    let total = outward + inward;
    let limit = ((total + 2) * CHAMFER_DIAG_COST as usize).min(u16::MAX as usize) as u16;
    let inside = chamfer_distance(mask, width, height, true, limit);
    let outside = chamfer_distance(mask, width, height, false, limit);
    let ortho = CHAMFER_ORTHO_COST as f32;
    mask.iter()
        .enumerate()
        .map(|(i, original)| {
            let level = if *original >= MASK_BINARY_THRESHOLD {
                outward as f32 * ortho + outside[i] as f32
            } else {
                outward as f32 * ortho - inside[i] as f32 + ortho
            };
            (level / (total as f32 * ortho) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// Nearest-neighbor resize for callers displaying hard class maps.
pub fn upsample_mask_nearest(plane: &[u8], sw: usize, sh: usize, iw: u32, ih: u32) -> Vec<u8> {
    let image = image::GrayImage::from_raw(sw as u32, sh as u32, plane.to_vec())
        .expect("mask plane dimensions match");
    image::imageops::resize(&image, iw, ih, image::imageops::FilterType::Nearest).into_raw()
}

pub fn upsample_mask(plane: &[u8], sw: usize, sh: usize, iw: u32, ih: u32) -> Vec<u8> {
    let image = image::GrayImage::from_raw(sw as u32, sh as u32, plane.to_vec())
        .expect("mask plane dimensions match");
    image::imageops::resize(&image, iw, ih, image::imageops::FilterType::Triangle).into_raw()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crop(rect: [u32; 4], task: [f32; 4], class: usize) -> PersonCrop {
        let plane = (OUTPUT_HW[0] * OUTPUT_HW[1]) as usize;
        let mut logits = vec![-20.0; 29 * plane];
        logits[class * plane..(class + 1) * plane].fill(20.0);
        PersonCrop {
            rect,
            classes: vec![class as u8; plane],
            logits,
            task_logits: task.into_iter().flat_map(|z| vec![z; plane]).collect(),
            out_width: OUTPUT_HW[1],
            out_height: OUTPUT_HW[0],
            geometry: CropGeometry::new(rect[2] - rect[0], rect[3] - rect[1]).unwrap(),
            calibration: Calibration {
                a: [1.0; 4],
                b: [0.0; 4],
            },
        }
    }

    #[test]
    fn person_rect_expands_without_aspect_stretch() {
        let rect = person_rect([400.0, 100.0, 500.0, 900.0], 1600, 1000).unwrap();
        assert_eq!(rect, [392, 36, 508, 964]);
        let geometry = CropGeometry::new(116, 928).unwrap();
        assert_eq!(geometry.resized_hw, [1024, 128]);
        assert_eq!(geometry.pad_ltrb, [320, 0, 320, 0]);
    }

    #[test]
    fn single_person_small_roi_gate_and_top_clip_expansion() {
        // Scenic lone person (~9% area) triggers high-res ROI crop; close-up portrait (~48%) stays full-frame.
        assert!(should_crop_single_person([600.0, 300.0, 900.0, 780.0], 1600, 1000));
        assert!(!should_crop_single_person([200.0, 50.0, 1000.0, 950.0], 1600, 1000));
        // Degenerate / tiny boxes stay on full-frame path.
        assert!(!should_crop_single_person([10.0, 10.0, 20.0, 20.0], 1600, 1000));
        assert!(!should_crop_single_person([f32::NAN, 0.0, 100.0, 100.0], 1600, 1000));

        // Top-edge clipping expands upward by ceil(h/3) and clamps cleanly at 0.
        let top_clip = garment::ClippedEdges { top: true, ..Default::default() };
        assert!(top_clip.any() && top_clip.has_person_clip());
        assert_eq!(garment::expanded_rect([400, 200, 600, 500], top_clip, 1600, 1000), [400, 100, 600, 500]);
        assert_eq!(garment::expanded_rect([400, 40, 600, 340], top_clip, 1600, 1000), [400, 0, 600, 340]);

        // Clipped-edge detector flags top edge when person reaches y=0 inside a non-border crop.
        let c_mid = crop([400, 200, 600, 500], [0.0, 0.0, 10.0, 10.0], 2);
        let edges_mid = c_mid.clipped_edges(1600, 1000).unwrap();
        assert!(edges_mid.top && edges_mid.left && edges_mid.right);
        let c_top = crop([400, 0, 600, 500], [0.0, 0.0, 10.0, 10.0], 2);
        assert!(!c_top.clipped_edges(1600, 1000).unwrap().top);
    }

    #[test]
    fn person_rect_clamps_at_image_edges() {
        assert_eq!(
            person_rect([0.0, 0.0, 100.0, 1000.0], 100, 1000).unwrap(),
            [0, 0, 100, 1000]
        );
        assert!(person_rect([f32::NAN, 0.0, 1.0, 1.0], 100, 100).is_err());
        assert!(person_rect([200.0, 0.0, 300.0, 100.0], 100, 100).is_err());
        let g = CropGeometry::new(5, 3).unwrap();
        assert_eq!(g.resized_hw, [461, 768]);
        assert_eq!(g.pad_ltrb, [0, 281, 0, 282]);
    }

    #[test]
    fn inverse_geometry_uses_pixel_centers_and_valid_taps() {
        // The v5 inverse clamps taps to valid centers, without a boundary shift.
        let g = CropGeometry {
            resized_hw: [1024, 768],
            pad_ltrb: [0; 4],
        };
        assert_eq!(g.output_axis(0, 768, 384, false).unwrap(), (0, 1, 0.0));
        assert_eq!(g.output_axis(1, 768, 384, false).unwrap(), (0, 1, 0.25));
        let odd = CropGeometry::new(5, 3).unwrap();
        let (first, _, _) = odd.output_axis(0, 3, 512, true).unwrap();
        assert!(first >= 140);
        assert!(CropGeometry::new(0, 1).is_err());
        let invalid = CropGeometry {
            resized_hw: [0, 768],
            pad_ltrb: [0, 512, 0, 512],
        };
        assert!(invalid.output_axis(0, 1, 512, true).is_err());
        let image = RgbImage::from_pixel(5, 3, image::Rgb([20, 80, 140]));
        let input = prepare_input(&image, [0, 0, 5, 3], odd);
        for channel in 0..3 {
            assert_eq!(
                input[[0, channel, 0, 0]],
                (PAD_RGB[channel] as f32 / 255.0 - MEAN[channel]) / STD[channel]
            );
            assert_eq!(
                input[[0, channel, 281, 0]],
                ([20.0, 80.0, 140.0][channel] / 255.0 - MEAN[channel]) / STD[channel]
            );
        }
    }

    #[test]
    fn background_is_complement_of_final_person_without_feather() {
        let mut parsed = ParsedPersons::empty(1, 1);
        parsed.crops[0] = Some(crop([0, 0, 1, 1], [0.0, 0.0, 0.0, 0.0], 0));
        let result = parsed.finish().unwrap();
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::WholePerson as usize],
            128
        );
        assert_eq!(result.local_tone_bank[BACKGROUND_CHANNEL], 128);
    }

    #[test]
    fn removed_segface_channels_remain_zero() {
        let mut parsed = ParsedPersons::empty(1, 1);
        parsed.crops[0] = Some(crop([0, 0, 1, 1], [-20.0, -20.0, -20.0, 20.0], 3));
        let result = parsed.finish().unwrap();
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::FaceSkin as usize],
            0
        );
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::BodySkin as usize],
            0
        );
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::AllSkin as usize],
            0
        );
    }

    #[test]
    fn segnext_is_authoritative_for_face_parts() {
        let mut unowned = [0.0; LOCAL_TONE_SEMANTICS];
        unowned[LocalToneSemantic::WholePerson as usize] = 1.0;
        let mut face_parts = [0.0; crate::parser::SOFT_PARTS];
        face_parts[crate::parser::SOFT_NECK] = 0.9;
        merge_face(&mut unowned, face_parts, false);
        assert_eq!(unowned[LocalToneSemantic::BodySkin as usize], 0.0);
        assert_eq!(unowned[LocalToneSemantic::NeckSkin as usize], 0.0);
        let mut parsed = ParsedPersons::empty(1, 1);
        parsed.crops[0] = Some(crop([0, 0, 1, 1], [-20.0, 20.0, 20.0, 0.0], 26));
        parsed.neck_owned[0] = true;
        parsed
            .set_face_mask(
                0,
                crate::parser::FaceMask {
                    rect: [0, 0, 1],
                    soft_parts: vec![[200, 180, 160, 140, 200, 220, 230, 240, 100, 80, 0, 0, 0, 0, 0]],
                    aux_parts: None,
                    width: 1,
                    height: 1,
                },
                true,
            )
            .unwrap();
        let result = parsed.finish().unwrap();
        for semantic in [
            LocalToneSemantic::BodySkin,
            LocalToneSemantic::FaceSkin,
            LocalToneSemantic::AllSkin,
            LocalToneSemantic::Clothes,
            LocalToneSemantic::Hair,
            LocalToneSemantic::Teeth,
        ] {
            assert_eq!(result.local_tone_bank[semantic as usize], 128);
        }
        assert_eq!(result.rgba[0], 128);
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::EyeWhite as usize],
            100
        );
        assert_eq!(result.local_tone_bank[LocalToneSemantic::Iris as usize], 80);
    }

    #[test]
    fn semantic_head_supplies_auxiliary_mouth_parts_without_body_skin() {
        let mut parsed = ParsedPersons::empty(1, 1);
        parsed.crops[0] = Some(crop([0, 0, 1, 1], [-20.0, -20.0, -20.0, 20.0], 26));
        let result = parsed.finish().unwrap();
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::Teeth as usize],
            255
        );
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::Mouth as usize],
            255
        );
        assert_eq!(
            result.local_tone_bank[LocalToneSemantic::BodySkin as usize],
            0
        );
    }

    #[test]
    fn calibrated_task_heads_preserve_slot_and_roi_boundaries() {
        let mut parsed = ParsedPersons::empty(2, 1);
        let mut c = crop([0, 0, 1, 1], [0.0, 20.0, -20.0, 20.0], 4);
        c.calibration = Calibration {
            a: [2.0; 4],
            b: [-1.0; 4],
        };
        parsed.crops[1] = Some(c);
        let result = parsed.finish().unwrap();
        let base = LOCAL_TONE_SEMANTICS;
        assert_eq!(
            result.local_tone_bank[base + LocalToneSemantic::BodySkin as usize],
            69
        );
        assert_eq!(
            result.local_tone_bank[base + LocalToneSemantic::Hair as usize],
            0
        );
        assert_eq!(
            result.local_tone_bank[base + LocalToneSemantic::Clothes as usize],
            255
        );
        assert_eq!(
            result.local_tone_bank
                [LOCAL_TONE_CHANNELS + base + LocalToneSemantic::Clothes as usize],
            0
        );
        assert_eq!(result.local_tone_bank[LOCAL_TONE_CHANNELS + BACKGROUND_CHANNEL], 255);
    }

    #[test]
    fn segnext_hair_augments_body_parser_without_person_clamp() {
        let mut parsed = ParsedPersons::empty(1, 1);
        // BodyParser predicts faint hair & person (e.g. thin flyaway strand), while SegNeXt finds strong hair (220).
        parsed.crops[0] = Some(crop([0, 0, 1, 1], [-20.0, -20.0, -2.0, -2.0], 26));
        parsed
            .set_face_mask(
                0,
                crate::parser::FaceMask {
                    rect: [0, 0, 1],
                    soft_parts: vec![[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 220, 0, 0, 0, 0]],
                    aux_parts: None,
                    width: 1,
                    height: 1,
                },
                true,
            )
            .unwrap();
        let result = parsed.finish().unwrap();
        assert_eq!(result.local_tone_bank[LocalToneSemantic::Hair as usize], 220);
        assert_eq!(result.local_tone_bank[LocalToneSemantic::WholePerson as usize], 220);
    }
}
