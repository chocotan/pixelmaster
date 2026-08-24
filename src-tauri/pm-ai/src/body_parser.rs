//! SCHP ATR-18 human parsing (INT8 ONNX).
//! Produces whole-person, face-skin, all-skin, clothing/accessory, and hair
//! masks. One shared pose-ownership field assigns every semantic to stable
//! person slots; the legacy RGBA all-skin view remains available to beauty.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;
use std::collections::VecDeque;

use crate::{pose::PoseInstance, Face};

/// Model-specific layout: SCHP ATR-18 (512x512, BGR-style ImageNet stats,
/// face=11, limbs=12..15) and FASHN Human Parser SegFormer-B4 (384x576,
/// ImageNet stats, face=1, hair=2, limbs=arms/hands/legs=12/13/14).
struct ParserSpec {
    width: u32,
    height: u32,
    mean: [f32; 3],
    std: [f32; 3],
    cls_face: u8,
    cls_hair: u8,
    /// limb classes used to seed skin growth
    limbs: &'static [u8],
    /// classes folded into the 全部衣服 semantic
    clothes: &'static [u8],
    /// classes excluded from skin candidates (background, hair, glasses...)
    skin_exclude: &'static [u8],
}

const SCHP_SPEC: ParserSpec = ParserSpec {
    width: 512,
    height: 512,
    mean: [0.406, 0.456, 0.485],
    std: [0.225, 0.224, 0.229],
    cls_face: 11,
    cls_hair: 2,
    limbs: &[12, 13, 14, 15],
    clothes: &[4, 5, 6, 7, 8, 9, 10, 17],
    skin_exclude: &[0, 1, 2, 3],
};

const FASHN_SPEC: ParserSpec = ParserSpec {
    width: 384,
    height: 576,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    cls_face: 1,
    cls_hair: 2,
    limbs: &[12, 13, 14],
    clothes: &[3, 4, 5, 6, 7, 10],
    skin_exclude: &[0, 2, 11],
};

fn spec_for(model_path: &str) -> &'static ParserSpec {
    if model_path.contains("fashn") {
        &FASHN_SPEC
    } else {
        &SCHP_SPEC
    }
}
pub const LOCAL_TONE_PERSON_SLOTS: usize = 4;
pub const LOCAL_TONE_SEMANTICS: usize = 5;
pub const LOCAL_TONE_CHANNELS: usize = LOCAL_TONE_PERSON_SLOTS * LOCAL_TONE_SEMANTICS;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(usize)]
pub enum LocalToneSemantic {
    WholePerson = 0,
    FaceSkin = 1,
    AllSkin = 2,
    Clothes = 3,
    Hair = 4,
}

#[derive(Debug, Clone)]
pub struct BodySemanticMasks {
    /// Interleaved whole-person, face-skin, all-skin, clothes, and hair masks.
    pub interleaved: Vec<u8>,
}

impl BodySemanticMasks {
    fn value(&self, pixel: usize, semantic: LocalToneSemantic) -> u8 {
        self.interleaved[pixel * LOCAL_TONE_SEMANTICS + semantic as usize]
    }
}

pub struct BodyParser {
    session: Session,
    spec: &'static ParserSpec,
}

impl BodyParser {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Ok(Self {
            session,
            spec: spec_for(model_path),
        })
    }

    /// Parse the full analysis image into five soft semantic masks at image size.
    pub fn parse(&mut self, img: &image::RgbImage) -> Result<BodySemanticMasks> {
        let spec = self.spec;
        let (iw, ih) = img.dimensions();
        let resized = image::imageops::resize(
            img,
            spec.width,
            spec.height,
            image::imageops::FilterType::Triangle,
        );
        let mut input =
            Array4::<f32>::zeros((1, 3, spec.height as usize, spec.width as usize));
        for y in 0..spec.height {
            for x in 0..spec.width {
                let p = resized.get_pixel(x, y).0;
                for ch in 0..3 {
                    input[[0, ch, y as usize, x as usize]] =
                        (p[ch] as f32 / 255.0 - spec.mean[ch]) / spec.std[ch];
                }
            }
        }
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|e| anyhow::anyhow!("body parse run: {e:?}"))?;
        let (_, value) = outputs.iter().next().context("body parser has no output")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        anyhow::ensure!(
            dims.len() == 4 && dims[1] >= 16,
            "unexpected body parsing output {dims:?}"
        );
        if std::env::var("PM_AI_DEBUG").is_ok() {
            eprintln!("[body] output={dims:?}");
        }
        let (nc, sh, sw) = (dims[1], dims[2], dims[3]);
        let mut classes = vec![0u8; sh * sw];
        let mut small = vec![0u8; sh * sw];
        let mut histogram = vec![0usize; nc];
        for i in 0..sh * sw {
            let mut best = 0usize;
            let mut best_v = f32::MIN;
            for c in 0..nc {
                let v = data[c * sh * sw + i];
                if v > best_v {
                    best_v = v;
                    best = c;
                }
            }
            let class = best as u8;
            classes[i] = class;
            histogram[best] += 1;
        }
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let present: Vec<_> = histogram
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(c, n)| (c, *n))
                .collect();
            eprintln!("[body] classes={present:?}");
        }
        // Use the detected face as an adaptive chroma reference. SCHP can
        // occasionally classify pale sleeves as arms; the chroma gate removes
        // those false positives while tolerating scene-specific lighting.
        let mut ref_cb = 0.0f32;
        let mut ref_cr = 0.0f32;
        let mut ref_n = 0usize;
        for (i, class) in classes.iter().enumerate() {
            if *class != spec.cls_face {
                continue;
            }
            let p = resized.get_pixel((i % sw) as u32, (i / sw) as u32).0;
            let (cb, cr) = chroma(p);
            ref_cb += cb;
            ref_cr += cr;
            ref_n += 1;
        }
        if ref_n > 0 {
            ref_cb /= ref_n as f32;
            ref_cr /= ref_n as f32;
        } else {
            (ref_cb, ref_cr) = (0.42, 0.60);
        }
        // Seed skin components from face and parsed arms/legs, then grow only
        // through connected, face-color-compatible pixels inside the person.
        // This recovers a forearm mislabeled as clothing without selecting all
        // skin-colored garments and ornaments.
        let mut candidate = vec![false; sh * sw];
        let mut near_limb = vec![false; sh * sw];
        let radius = ((14 * sh.max(sw) as i32) / 512).max(3);
        for i in 0..sh * sw {
            let class = classes[i];
            let p = resized.get_pixel((i % sw) as u32, (i / sw) as u32).0;
            candidate[i] =
                !spec.skin_exclude.contains(&class) && skin_score(p, ref_cb, ref_cr) > 0.06;
            if spec.limbs.contains(&class) {
                let x = (i % sw) as i32;
                let y = (i / sw) as i32;
                for yy in (y - radius).max(0)..=(y + radius).min(sh as i32 - 1) {
                    for xx in (x - radius).max(0)..=(x + radius).min(sw as i32 - 1) {
                        if (xx - x).pow(2) + (yy - y).pow(2) <= radius.pow(2) {
                            near_limb[yy as usize * sw + xx as usize] = true;
                        }
                    }
                }
            }
        }
        let mut queue = VecDeque::new();
        for i in 0..sh * sw {
            if candidate[i] && (classes[i] == spec.cls_face || near_limb[i]) {
                small[i] = 255;
                queue.push_back(i);
            }
        }
        while let Some(i) = queue.pop_front() {
            let x = i % sw;
            let y = i / sw;
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx >= sw || ny >= sh {
                    continue;
                }
                let ni = ny * sw + nx;
                if candidate[ni] && small[ni] == 0 {
                    small[ni] = 255;
                    queue.push_back(ni);
                }
            }
        }
        // Labels come from spec: SCHP ATR-18 or FASHN Human Parser (see above).
        let plane = |keep: &[u8]| -> Vec<u8> {
            classes
                .iter()
                .map(|class| u8::from(keep.contains(class)) * 255)
                .collect()
        };
        let whole = upsample_mask(
            &classes
                .iter()
                .map(|class| u8::from(*class != 0) * 255)
                .collect::<Vec<_>>(),
            sw, sh, iw, ih,
        );
        let face = upsample_mask(&plane(&[spec.cls_face]), sw, sh, iw, ih);
        let clothes = upsample_mask(&plane(spec.clothes), sw, sh, iw, ih);
        let hair = upsample_mask(&plane(&[spec.cls_hair]), sw, sh, iw, ih);
        // Bilinear upsample gives soft edges instead of blocky nearest steps.
        let skin = upsample_mask(&small, sw, sh, iw, ih);
        let mut out = vec![0u8; (iw * ih) as usize * LOCAL_TONE_SEMANTICS];
        for y in 0..ih {
            for x in 0..iw {
                let pixel = (y * iw + x) as usize;
                let base = pixel * LOCAL_TONE_SEMANTICS;
                let rgb = img.get_pixel(x, y).0;
                let score = skin_score(rgb, ref_cb, ref_cr);
                out[base + LocalToneSemantic::WholePerson as usize] = whole[pixel];
                out[base + LocalToneSemantic::FaceSkin as usize] = face[pixel];
                out[base + LocalToneSemantic::AllSkin as usize] =
                    (skin[pixel] as f32 * score).round().clamp(0.0, 255.0) as u8;
                out[base + LocalToneSemantic::Clothes as usize] = clothes[pixel];
                out[base + LocalToneSemantic::Hair as usize] = hair[pixel];
            }
        }
        Ok(BodySemanticMasks { interleaved: out })
    }
}

/// Bilinear (triangle-filter) upsample of a 0/255 plane to image size.
pub fn upsample_mask(plane: &[u8], sw: usize, sh: usize, iw: u32, ih: u32) -> Vec<u8> {
    if iw as usize == sw && ih as usize == sh {
        return plane.to_vec();
    }
    let image = image::GrayImage::from_raw(sw as u32, sh as u32, plane.to_vec())
        .expect("mask plane dimensions match");
    image::imageops::resize(&image, iw, ih, image::imageops::FilterType::Triangle).into_raw()
}

#[derive(Debug, Clone)]
pub struct BodyInstances {
    /// Interleaved RGBA all-skin mask; each channel is one person slot.
    pub rgba: Vec<u8>,
    /// Interleaved person-major local-tone semantic bank (4 people x 5 semantics).
    pub local_tone_bank: Vec<u8>,
    /// Face index associated with each channel, or -1 when unused.
    pub slot_face_indices: [i32; 4],
    /// True when no reliable pose association exists and R contains the legacy union.
    pub legacy: bool,
}

/// Split one compatibility all-skin union by pose geometry.
pub fn split_body_mask(
    width: u32,
    height: u32,
    union: &[u8],
    poses: &[PoseInstance],
    faces: &[Face],
) -> BodyInstances {
    let pixel_count = width as usize * height as usize;
    let mut interleaved = vec![0u8; pixel_count * LOCAL_TONE_SEMANTICS];
    if union.len() == pixel_count {
        for (pixel, value) in union.iter().copied().enumerate() {
            interleaved[pixel * LOCAL_TONE_SEMANTICS + LocalToneSemantic::WholePerson as usize] =
                value;
            interleaved[pixel * LOCAL_TONE_SEMANTICS + LocalToneSemantic::AllSkin as usize] = value;
        }
    }
    split_body_semantics(
        width,
        height,
        &BodySemanticMasks { interleaved },
        poses,
        faces,
    )
}

/// Split five SCHP semantic masks by one shared pose-ownership field.
pub fn split_body_semantics(
    width: u32,
    height: u32,
    semantics: &BodySemanticMasks,
    poses: &[PoseInstance],
    faces: &[Face],
) -> BodyInstances {
    let pixel_count = width as usize * height as usize;
    let mut rgba = vec![0u8; pixel_count * LOCAL_TONE_PERSON_SLOTS];
    let mut local_tone_bank = vec![0u8; pixel_count * LOCAL_TONE_CHANNELS];
    if semantics.interleaved.len() != pixel_count * LOCAL_TONE_SEMANTICS {
        return BodyInstances {
            rgba,
            local_tone_bank,
            slot_face_indices: [-1; LOCAL_TONE_PERSON_SLOTS],
            legacy: true,
        };
    }

    let mut selected: Vec<&PoseInstance> = poses
        .iter()
        .filter(|pose| {
            pose.face_index.is_some_and(|index| {
                index < faces.len() && faces[index].person_id == Some(pose.person_id)
            })
        })
        .collect();
    selected.sort_by_key(|pose| pose.person_id);
    selected.truncate(LOCAL_TONE_PERSON_SLOTS);
    if selected.is_empty() {
        for pixel in 0..pixel_count {
            rgba[pixel * LOCAL_TONE_PERSON_SLOTS] =
                semantics.value(pixel, LocalToneSemantic::AllSkin);
            for semantic in 0..LOCAL_TONE_SEMANTICS {
                local_tone_bank[pixel * LOCAL_TONE_CHANNELS + semantic] =
                    semantics.interleaved[pixel * LOCAL_TONE_SEMANTICS + semantic];
            }
        }
        return BodyInstances {
            rgba,
            local_tone_bank,
            slot_face_indices: [-1; LOCAL_TONE_PERSON_SLOTS],
            legacy: true,
        };
    }

    let mut slot_face_indices = [-1; LOCAL_TONE_PERSON_SLOTS];
    for (slot, pose) in selected.iter().enumerate() {
        slot_face_indices[slot] = pose.face_index.unwrap() as i32;
    }
    let ownership_scale = width.max(height).div_ceil(512).max(1);
    let ownership_width = width.div_ceil(ownership_scale) as usize;
    let ownership_height = height.div_ceil(ownership_scale) as usize;
    let mut occupied = vec![false; ownership_width * ownership_height];
    for pixel in 0..pixel_count {
        if semantics.value(pixel, LocalToneSemantic::WholePerson) == 0 {
            continue;
        }
        let x = pixel % width as usize;
        let y = pixel / width as usize;
        occupied[(y / ownership_scale as usize) * ownership_width + x / ownership_scale as usize] =
            true;
    }
    let mut owners = vec![-1i8; ownership_width * ownership_height];
    for y in 0..ownership_height {
        for x in 0..ownership_width {
            let index = y * ownership_width + x;
            if !occupied[index] {
                continue;
            }
            let point = [
                ((x as f32 + 0.5) * ownership_scale as f32).min(width as f32 - 0.5),
                ((y as f32 + 0.5) * ownership_scale as f32).min(height as f32 - 0.5),
            ];
            if let Some(slot) = select_pose_slot(point, &selected) {
                owners[index] = slot as i8;
            }
        }
    }
    for pixel in 0..pixel_count {
        let x = pixel % width as usize;
        let y = pixel / width as usize;
        let owner =
            owners[(y / ownership_scale as usize) * ownership_width + x / ownership_scale as usize];
        if owner < 0 {
            continue;
        }
        let slot = owner as usize;
        let reliability = selected[slot].reliability.clamp(0.20, 1.0);
        for semantic in 0..LOCAL_TONE_SEMANTICS {
            let value = semantics.interleaved[pixel * LOCAL_TONE_SEMANTICS + semantic];
            local_tone_bank[pixel * LOCAL_TONE_CHANNELS + slot * LOCAL_TONE_SEMANTICS + semantic] =
                (value as f32 * reliability).round() as u8;
        }
        rgba[pixel * LOCAL_TONE_PERSON_SLOTS + slot] = local_tone_bank[pixel * LOCAL_TONE_CHANNELS
            + slot * LOCAL_TONE_SEMANTICS
            + LocalToneSemantic::AllSkin as usize];
    }
    BodyInstances {
        rgba,
        local_tone_bank,
        slot_face_indices,
        legacy: false,
    }
}

fn select_pose_slot(point: [f32; 2], poses: &[&PoseInstance]) -> Option<usize> {
    let mut scores = [(0usize, f32::NEG_INFINITY); 4];
    let mut count = 0usize;
    for (slot, pose) in poses.iter().enumerate() {
        if let Some(score) = pose_pixel_score(point, pose) {
            scores[count] = (slot, score);
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    scores[..count].sort_by(|left, right| right.1.total_cmp(&left.1));
    let (best_slot, best_score) = scores[0];
    if best_score < 0.10 {
        return None;
    }
    if count > 1 {
        let second_score = scores[1].1;
        if best_score - second_score < 0.12 || best_score < second_score * 1.18 {
            return None;
        }
    }
    Some(best_slot)
}

fn pose_pixel_score(point: [f32; 2], pose: &PoseInstance) -> Option<f32> {
    let width = (pose.bbox[2] - pose.bbox[0]).max(1.0);
    let height = (pose.bbox[3] - pose.bbox[1]).max(1.0);
    let expanded = [
        pose.bbox[0] - width * 0.06,
        pose.bbox[1] - height * 0.03,
        pose.bbox[2] + width * 0.06,
        pose.bbox[3] + height * 0.03,
    ];
    if point[0] < expanded[0]
        || point[0] > expanded[2]
        || point[1] < expanded[1]
        || point[1] > expanded[3]
    {
        return None;
    }

    const SEGMENTS: [(usize, usize); 16] = [
        (0, 5),
        (0, 6),
        (5, 6),
        (5, 7),
        (7, 9),
        (6, 8),
        (8, 10),
        (5, 11),
        (6, 12),
        (11, 12),
        (11, 13),
        (13, 15),
        (12, 14),
        (14, 16),
        (5, 12),
        (6, 11),
    ];
    let mut minimum = f32::INFINITY;
    for &(start, end) in &SEGMENTS {
        let a = pose.keypoints[start];
        let b = pose.keypoints[end];
        if a[2] >= 0.25 && b[2] >= 0.25 {
            minimum = minimum.min(distance_to_segment(point, [a[0], a[1]], [b[0], b[1]]));
        }
    }
    for keypoint in &pose.keypoints[5..] {
        if keypoint[2] >= 0.25 {
            minimum = minimum.min((point[0] - keypoint[0]).hypot(point[1] - keypoint[1]));
        }
    }
    if !minimum.is_finite() {
        let center = [
            (pose.bbox[0] + pose.bbox[2]) * 0.5,
            (pose.bbox[1] + pose.bbox[3]) * 0.5,
        ];
        minimum = (point[0] - center[0]).hypot(point[1] - center[1]);
    }
    let diagonal = width.hypot(height).max(1.0);
    let skeleton = (1.0 - minimum / (diagonal * 0.26)).clamp(0.0, 1.0);
    let center_x = (pose.bbox[0] + pose.bbox[2]) * 0.5;
    let horizontal = (1.0 - (point[0] - center_x).abs() / (width * 0.65)).clamp(0.0, 1.0);
    Some(skeleton * 0.82 + horizontal * 0.18)
}

fn distance_to_segment(point: [f32; 2], start: [f32; 2], end: [f32; 2]) -> f32 {
    let delta = [end[0] - start[0], end[1] - start[1]];
    let length_squared = delta[0] * delta[0] + delta[1] * delta[1];
    if length_squared <= 1e-6 {
        return (point[0] - start[0]).hypot(point[1] - start[1]);
    }
    let projection = (((point[0] - start[0]) * delta[0] + (point[1] - start[1]) * delta[1])
        / length_squared)
        .clamp(0.0, 1.0);
    let closest = [
        start[0] + delta[0] * projection,
        start[1] + delta[1] * projection,
    ];
    (point[0] - closest[0]).hypot(point[1] - closest[1])
}

impl crate::tensor_boundary::PreparedModelExecutor for BodyParser {
    fn model(&self) -> pm_render_contract::TensorModel {
        pm_render_contract::TensorModel::BodyParser
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<pm_render_contract::SealedTensorBundle> {
        crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            pm_render_contract::TensorModel::BodyParser,
            prepared,
        )
    }
}

fn chroma(p: [u8; 3]) -> (f32, f32) {
    let [r, g, b] = p.map(|v| v as f32 / 255.0);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    (0.564 * (b - y) + 0.5, 0.713 * (r - y) + 0.5)
}

fn skin_score(p: [u8; 3], ref_cb: f32, ref_cr: f32) -> f32 {
    let (cb, cr) = chroma(p);
    let [r, g, b] = p.map(|v| v as f32 / 255.0);
    let adaptive = (1.0 - smoothstep(0.08, 0.16, (cb - ref_cb).abs()))
        * (1.0 - smoothstep(0.06, 0.14, (cr - ref_cr).abs()));
    let skin_gate = smoothstep(0.53, 0.56, cr)
        * (1.0 - smoothstep(0.69, 0.74, cr))
        * smoothstep(0.31, 0.37, cb)
        * (1.0 - smoothstep(0.49, 0.53, cb))
        * smoothstep(0.025, 0.065, r - g)
        * smoothstep(-0.025, 0.025, g - b);
    adaptive * skin_gate
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(person_id: u8, center_x: f32) -> Face {
        Face {
            bbox: [center_x - 4.0, 2.0, center_x + 4.0, 10.0],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            skin_tone: [0.7, 0.5, 0.4],
            regions: None,
            person_id: Some(person_id),
            instance_id: None,
        }
    }

    fn pose(person_id: u8, face_index: usize, bbox: [f32; 4], center_x: f32) -> PoseInstance {
        let mut keypoints = [[0.0; 3]; 17];
        for (index, keypoint) in keypoints.iter_mut().enumerate() {
            *keypoint = [center_x, 5.0 + index as f32 * 1.7, 0.95];
        }
        PoseInstance {
            person_id,
            instance_id: None,
            bbox,
            score: 0.95,
            keypoints,
            face_index: Some(face_index),
            reliability: 1.0,
        }
    }

    #[test]
    fn splits_left_and_right_people_into_separate_channels() {
        let (width, height) = (100, 40);
        let union = vec![255; width * height];
        let faces = vec![face(0, 24.0), face(1, 76.0)];
        let poses = vec![
            pose(0, 0, [0.0, 0.0, 48.0, 40.0], 24.0),
            pose(1, 1, [52.0, 0.0, 100.0, 40.0], 76.0),
        ];
        let split = split_body_mask(width as u32, height as u32, &union, &poses, &faces);
        assert!(!split.legacy);
        assert_eq!(split.slot_face_indices, [0, 1, -1, -1]);
        assert!(split.rgba[(20 * width + 20) * 4] > 0);
        assert_eq!(split.rgba[(20 * width + 20) * 4 + 1], 0);
        assert!(split.rgba[(20 * width + 80) * 4 + 1] > 0);
        assert_eq!(split.rgba[(20 * width + 80) * 4], 0);
    }

    #[test]
    fn semantic_bank_uses_one_person_owner_for_every_semantic() {
        let (width, height) = (100usize, 40usize);
        let mut interleaved = vec![0; width * height * LOCAL_TONE_SEMANTICS];
        for pixel in 0..width * height {
            let x = pixel % width;
            let values = if x < 50 {
                [255, 11, 22, 33, 44]
            } else {
                [255, 55, 66, 77, 88]
            };
            interleaved[pixel * LOCAL_TONE_SEMANTICS..(pixel + 1) * LOCAL_TONE_SEMANTICS]
                .copy_from_slice(&values);
        }
        let faces = vec![face(0, 24.0), face(1, 76.0)];
        let poses = vec![
            pose(0, 0, [0.0, 0.0, 48.0, 40.0], 24.0),
            pose(1, 1, [52.0, 0.0, 100.0, 40.0], 76.0),
        ];
        let split = split_body_semantics(
            width as u32,
            height as u32,
            &BodySemanticMasks { interleaved },
            &poses,
            &faces,
        );

        let left = (20 * width + 20) * LOCAL_TONE_CHANNELS;
        assert_eq!(
            &split.local_tone_bank[left..left + 5],
            &[255, 11, 22, 33, 44]
        );
        assert_eq!(&split.local_tone_bank[left + 5..left + 10], &[0; 5]);
        assert_eq!(split.rgba[(20 * width + 20) * 4], 22);

        let right = (20 * width + 80) * LOCAL_TONE_CHANNELS;
        assert_eq!(&split.local_tone_bank[right..right + 5], &[0; 5]);
        assert_eq!(
            &split.local_tone_bank[right + 5..right + 10],
            &[255, 55, 66, 77, 88]
        );
        assert_eq!(split.rgba[(20 * width + 80) * 4 + 1], 66);
    }

    #[test]
    fn preserves_non_identity_person_to_face_mapping() {
        let (width, height) = (100, 40);
        let union = vec![255; width * height];
        let faces = vec![face(1, 76.0), face(0, 24.0)];
        let poses = vec![
            pose(0, 1, [0.0, 0.0, 48.0, 40.0], 24.0),
            pose(1, 0, [52.0, 0.0, 100.0, 40.0], 76.0),
        ];
        let split = split_body_mask(width as u32, height as u32, &union, &poses, &faces);
        assert_eq!(split.slot_face_indices, [1, 0, -1, -1]);
        assert!(split.rgba[(20 * width + 20) * 4] > 0);
        assert!(split.rgba[(20 * width + 80) * 4 + 1] > 0);
    }

    #[test]
    fn drops_ambiguous_touching_region() {
        let (width, height) = (100, 40);
        let union = vec![255; width * height];
        let faces = vec![face(0, 42.0), face(1, 58.0)];
        let poses = vec![
            pose(0, 0, [0.0, 0.0, 70.0, 40.0], 42.0),
            pose(1, 1, [30.0, 0.0, 100.0, 40.0], 58.0),
        ];
        let split = split_body_mask(width as u32, height as u32, &union, &poses, &faces);
        let center = (20 * width + 50) * 4;
        assert_eq!(&split.rgba[center..center + 4], &[0, 0, 0, 0]);
        assert!(split.rgba[(20 * width + 32) * 4] > 0);
        assert!(split.rgba[(20 * width + 68) * 4 + 1] > 0);
    }

    #[test]
    fn truncates_to_four_pose_slots() {
        let (width, height) = (100, 40);
        let union = vec![255; width * height];
        let faces: Vec<_> = (0..5)
            .map(|index| face(index, 10.0 + index as f32 * 18.0))
            .collect();
        let poses: Vec<_> = (0..5)
            .map(|index| {
                let center = 10.0 + index as f32 * 18.0;
                pose(
                    index,
                    index as usize,
                    [center - 8.0, 0.0, center + 8.0, 40.0],
                    center,
                )
            })
            .collect();
        let split = split_body_mask(width as u32, height as u32, &union, &poses, &faces);
        assert_eq!(split.slot_face_indices, [0, 1, 2, 3]);
        for (slot, x) in [10usize, 28, 46, 64].into_iter().enumerate() {
            assert!(split.rgba[(20 * width + x) * 4 + slot] > 0);
        }
        let fifth = (20 * width + 82) * 4;
        assert_eq!(&split.rgba[fifth..fifth + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn no_pose_preserves_legacy_union_in_red_channel() {
        let union = vec![0, 64, 255, 7];
        let split = split_body_mask(2, 2, &union, &[], &[]);
        assert!(split.legacy);
        assert_eq!(split.slot_face_indices, [-1; 4]);
        assert_eq!(
            split.rgba,
            vec![0, 0, 0, 0, 64, 0, 0, 0, 255, 0, 0, 0, 7, 0, 0, 0]
        );
    }
}
