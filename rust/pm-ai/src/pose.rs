//! Sapiens2-0.4B 308-keypoint pose, exposing its COCO-17 prefix to the
//! existing identity and person-slot contracts.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;
use serde::{Deserialize, Serialize};

use crate::Face;

const INPUT_SIZE: u32 = 640;
const SAPIENS2_W: u32 = 768;
const SAPIENS2_H: u32 = 1024;
const SAPIENS2_HEATMAP_W: usize = 192;
const SAPIENS2_HEATMAP_H: usize = 256;
const SAPIENS2_KEYPOINTS: usize = 308;
const SAPIENS2_MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const SAPIENS2_STD: [f32; 3] = [58.395, 57.12, 57.375];
const CONFIDENCE_THRESHOLD: f32 = 0.25;
const KEYPOINT_THRESHOLD: f32 = 0.35;
const NMS_THRESHOLD: f32 = 0.45;
const MAX_PERSONS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoseInstance {
    /// Runtime-only compatibility slot, reassigned from current bbox order.
    pub person_id: u8,
    /// Persistent entity identity assigned only by single-photo reconciliation.
    #[serde(default)]
    pub instance_id: Option<pm_domain::InstanceId>,
    /// [x1, y1, x2, y2] in image pixels.
    pub bbox: [f32; 4],
    pub score: f32,
    /// COCO 17 keypoints, each [x, y, confidence].
    pub keypoints: [[f32; 3]; 17],
    /// Runtime face-array link for body-slot compilation; never persistent identity authority.
    #[serde(default)]
    pub face_index: Option<usize>,
    /// Confidence used to attenuate person-scoped body edits.
    pub reliability: f32,
}

#[derive(Debug, Clone, Copy)]
struct Letterbox {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    source_width: u32,
    source_height: u32,
}

pub struct PoseEstimator {
    session: Session,
}

impl PoseEstimator {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Ok(Self { session })
    }

    pub fn detect(&mut self, image: &image::RgbImage) -> Result<Vec<PoseInstance>> {
        self.detect_with_limit(image, MAX_PERSONS, CONFIDENCE_THRESHOLD)
    }

    pub fn detect_with_limit(
        &mut self,
        image: &image::RgbImage,
        max_persons: usize,
        conf_threshold: f32,
    ) -> Result<Vec<PoseInstance>> {
        let (input, letterbox) = prepare_input(image);
        let value =
            ort::value::Value::from_array(input).map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|error| anyhow::anyhow!("yolov8n pose run: {error:?}"))?;
        let (_, output) = outputs
            .iter()
            .next()
            .context("yolov8n pose has no output")?;
        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let dimensions: Vec<usize> = shape.iter().map(|value| *value as usize).collect();
        decode_output_with_limit(&dimensions, data, letterbox, max_persons, conf_threshold)
    }

    /// Detect COCO-17 poses across the image using lightweight single-pass YOLOv8n-Pose.
    pub fn detect_boxes(
        &mut self,
        image: &image::RgbImage,
        _boxes: &[[f32; 4]],
    ) -> Result<Vec<PoseInstance>> {
        self.detect(image)
    }

    fn detect_box(&mut self, image: &image::RgbImage, bbox: [f32; 4]) -> Result<PoseInstance> {
        let rect = pose_rect(bbox, image.width(), image.height());
        let crop = image::imageops::crop_imm(
            image,
            rect[0],
            rect[1],
            rect[2] - rect[0],
            rect[3] - rect[1],
        )
        .to_image();
        let input = prepare_sapiens2_input(&crop);
        let value =
            ort::value::Value::from_array(input).map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|error| anyhow::anyhow!("sapiens2 pose run: {error:?}"))?;
        let (_, output) = outputs
            .iter()
            .next()
            .context("sapiens2 pose has no output")?;
        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let dimensions: Vec<usize> = shape.iter().map(|value| *value as usize).collect();
        let mut pose = decode_sapiens2_output(&dimensions, data, crop.width(), crop.height())?
            .into_iter()
            .next()
            .context("sapiens2 pose found no person")?;
        let sx = (rect[2] - rect[0]) as f32 / crop.width() as f32;
        let sy = (rect[3] - rect[1]) as f32 / crop.height() as f32;
        pose.bbox = normalized_bbox(bbox, image.width(), image.height());
        for point in &mut pose.keypoints {
            point[0] = point[0] * sx + rect[0] as f32;
            point[1] = point[1] * sy + rect[1] as f32;
        }
        Ok(pose)
    }
}

impl crate::tensor_boundary::PreparedModelExecutor for PoseEstimator {
    fn model(&self) -> pm_render_contract::TensorModel {
        pm_render_contract::TensorModel::Pose
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<pm_render_contract::SealedTensorBundle> {
        crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            pm_render_contract::TensorModel::Pose,
            prepared,
        )
    }
}

fn normalized_bbox(bbox: [f32; 4], iw: u32, ih: u32) -> [f32; 4] {
    let (iw, ih) = (iw as f32, ih as f32);
    [
        bbox[0].min(bbox[2]).clamp(0.0, iw - 1.0),
        bbox[1].min(bbox[3]).clamp(0.0, ih - 1.0),
        bbox[0].max(bbox[2]).clamp(1.0, iw),
        bbox[1].max(bbox[3]).clamp(1.0, ih),
    ]
}

fn pose_rect(bbox: [f32; 4], iw: u32, ih: u32) -> [u32; 4] {
    let [mut x0, mut y0, mut x1, mut y1] = normalized_bbox(bbox, iw, ih);
    let (iw, ih) = (iw as f32, ih as f32);
    let (w, h) = (x1 - x0, y1 - y0);
    if w / h < 0.75 {
        let target = (h * 0.75).min(iw);
        let cx = (x0 + x1) * 0.5;
        x0 = (cx - target * 0.5).max(0.0);
        x1 = (x0 + target).min(iw);
        x0 = (x1 - target).max(0.0);
    } else if w / h > 0.75 {
        let target = (w / 0.75).min(ih);
        let cy = (y0 + y1) * 0.5;
        y0 = (cy - target * 0.5).max(0.0);
        y1 = (y0 + target).min(ih);
        y0 = (y1 - target).max(0.0);
    }
    [
        x0.floor() as u32,
        y0.floor() as u32,
        x1.ceil() as u32,
        y1.ceil() as u32,
    ]
}
fn prepare_sapiens2_input(image: &image::RgbImage) -> Array4<f32> {
    let resized = image::imageops::resize(
        image,
        SAPIENS2_W,
        SAPIENS2_H,
        image::imageops::FilterType::Triangle,
    );
    let mut input = Array4::<f32>::zeros((1, 3, SAPIENS2_H as usize, SAPIENS2_W as usize));
    for y in 0..SAPIENS2_H {
        for x in 0..SAPIENS2_W {
            let pixel = resized.get_pixel(x, y).0;
            for channel in 0..3 {
                input[[0, channel, y as usize, x as usize]] =
                    (pixel[channel] as f32 - SAPIENS2_MEAN[channel]) / SAPIENS2_STD[channel];
            }
        }
    }
    input
}

fn decode_sapiens2_output(
    dimensions: &[usize],
    data: &[f32],
    image_width: u32,
    image_height: u32,
) -> Result<Vec<PoseInstance>> {
    anyhow::ensure!(
        dimensions
            == [
                1,
                SAPIENS2_KEYPOINTS,
                SAPIENS2_HEATMAP_H,
                SAPIENS2_HEATMAP_W
            ],
        "unexpected sapiens2 pose output {dimensions:?}"
    );
    let plane = SAPIENS2_HEATMAP_W * SAPIENS2_HEATMAP_H;
    anyhow::ensure!(
        data.len() == SAPIENS2_KEYPOINTS * plane,
        "truncated sapiens2 pose output"
    );
    let mut keypoints = [[0.0; 3]; 17];
    let mut visible = Vec::new();
    for index in 0..SAPIENS2_KEYPOINTS {
        let heatmap = &data[index * plane..(index + 1) * plane];
        let (best, &score) = heatmap
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .context("empty sapiens2 pose heatmap")?;
        let (x, y) = (best % SAPIENS2_HEATMAP_W, best / SAPIENS2_HEATMAP_W);
        let dx = if x > 0 && x + 1 < SAPIENS2_HEATMAP_W {
            (heatmap[y * SAPIENS2_HEATMAP_W + x + 1] - heatmap[y * SAPIENS2_HEATMAP_W + x - 1])
                .signum()
                * 0.25
        } else {
            0.0
        };
        let dy = if y > 0 && y + 1 < SAPIENS2_HEATMAP_H {
            (heatmap[(y + 1) * SAPIENS2_HEATMAP_W + x] - heatmap[(y - 1) * SAPIENS2_HEATMAP_W + x])
                .signum()
                * 0.25
        } else {
            0.0
        };
        let px = ((x as f32 + dx) / SAPIENS2_HEATMAP_W as f32 * image_width as f32)
            .clamp(0.0, image_width as f32);
        let py = ((y as f32 + dy) / SAPIENS2_HEATMAP_H as f32 * image_height as f32)
            .clamp(0.0, image_height as f32);
        let confidence = score.clamp(0.0, 1.0);
        if index < 17 {
            keypoints[index] = [px, py, confidence];
        }
        if confidence >= KEYPOINT_THRESHOLD {
            visible.push([px, py]);
        }
    }
    if visible.len() < 5 {
        return Ok(Vec::new());
    }
    let mut bbox = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for [x, y] in visible {
        bbox[0] = bbox[0].min(x);
        bbox[1] = bbox[1].min(y);
        bbox[2] = bbox[2].max(x);
        bbox[3] = bbox[3].max(y);
    }
    let margin_x = (bbox[2] - bbox[0]) * 0.08;
    let margin_y = (bbox[3] - bbox[1]) * 0.08;
    bbox = [
        (bbox[0] - margin_x).max(0.0),
        (bbox[1] - margin_y).max(0.0),
        (bbox[2] + margin_x).min(image_width as f32),
        (bbox[3] + margin_y).min(image_height as f32),
    ];
    let reliability = pose_reliability(&keypoints);
    Ok(vec![PoseInstance {
        person_id: 0,
        instance_id: None,
        bbox,
        score: reliability,
        keypoints,
        face_index: None,
        reliability,
    }])
}

fn prepare_input(image: &image::RgbImage) -> (Array4<f32>, Letterbox) {
    let (width, height) = image.dimensions();
    let scale = (INPUT_SIZE as f32 / width as f32).min(INPUT_SIZE as f32 / height as f32);
    let resized_width = (width as f32 * scale).round().max(1.0) as u32;
    let resized_height = (height as f32 * scale).round().max(1.0) as u32;
    let pad_x = (INPUT_SIZE - resized_width) as f32 * 0.5;
    let pad_y = (INPUT_SIZE - resized_height) as f32 * 0.5;
    let left = pad_x.floor() as u32;
    let top = pad_y.floor() as u32;
    let resized = image::imageops::resize(
        image,
        resized_width,
        resized_height,
        image::imageops::FilterType::Triangle,
    );
    let mut input = Array4::<f32>::from_elem(
        (1, 3, INPUT_SIZE as usize, INPUT_SIZE as usize),
        114.0 / 255.0,
    );
    for y in 0..resized_height {
        for x in 0..resized_width {
            let pixel = resized.get_pixel(x, y).0;
            for channel in 0..3 {
                input[[0, channel, (top + y) as usize, (left + x) as usize]] =
                    pixel[channel] as f32 / 255.0;
            }
        }
    }
    (
        input,
        Letterbox {
            scale,
            pad_x: left as f32,
            pad_y: top as f32,
            source_width: width,
            source_height: height,
        },
    )
}

fn decode_output(
    dimensions: &[usize],
    data: &[f32],
    letterbox: Letterbox,
) -> Result<Vec<PoseInstance>> {
    decode_output_with_limit(dimensions, data, letterbox, MAX_PERSONS, CONFIDENCE_THRESHOLD)
}

fn decode_output_with_limit(
    dimensions: &[usize],
    data: &[f32],
    letterbox: Letterbox,
    max_persons: usize,
    conf_threshold: f32,
) -> Result<Vec<PoseInstance>> {
    anyhow::ensure!(
        dimensions.len() == 3 && dimensions[0] == 1,
        "unexpected pose output {dimensions:?}"
    );
    let (candidates, features, feature_major) = if dimensions[1] == 56 {
        (dimensions[2], dimensions[1], true)
    } else if dimensions[2] == 56 {
        (dimensions[1], dimensions[2], false)
    } else {
        anyhow::bail!("unexpected pose output {dimensions:?}");
    };
    anyhow::ensure!(data.len() == candidates * features, "truncated pose output");
    let at = |candidate: usize, feature: usize| {
        if feature_major {
            data[feature * candidates + candidate]
        } else {
            data[candidate * features + feature]
        }
    };

    let mut poses = Vec::new();
    for candidate in 0..candidates {
        let score = at(candidate, 4);
        if score < conf_threshold || !score.is_finite() {
            continue;
        }
        let center_x = at(candidate, 0);
        let center_y = at(candidate, 1);
        let width = at(candidate, 2).max(0.0);
        let height = at(candidate, 3).max(0.0);
        let mut bbox = [
            (center_x - width * 0.5 - letterbox.pad_x) / letterbox.scale,
            (center_y - height * 0.5 - letterbox.pad_y) / letterbox.scale,
            (center_x + width * 0.5 - letterbox.pad_x) / letterbox.scale,
            (center_y + height * 0.5 - letterbox.pad_y) / letterbox.scale,
        ];
        bbox[0] = bbox[0].clamp(0.0, letterbox.source_width as f32);
        bbox[1] = bbox[1].clamp(0.0, letterbox.source_height as f32);
        bbox[2] = bbox[2].clamp(0.0, letterbox.source_width as f32);
        bbox[3] = bbox[3].clamp(0.0, letterbox.source_height as f32);
        if bbox[2] - bbox[0] < 2.0 || bbox[3] - bbox[1] < 2.0 {
            continue;
        }
        let mut keypoints = [[0.0; 3]; 17];
        for (index, keypoint) in keypoints.iter_mut().enumerate() {
            keypoint[0] = ((at(candidate, 5 + index * 3) - letterbox.pad_x) / letterbox.scale)
                .clamp(0.0, letterbox.source_width as f32);
            keypoint[1] = ((at(candidate, 6 + index * 3) - letterbox.pad_y) / letterbox.scale)
                .clamp(0.0, letterbox.source_height as f32);
            keypoint[2] = at(candidate, 7 + index * 3).clamp(0.0, 1.0);
        }
        poses.push(PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox,
            score,
            reliability: pose_reliability(&keypoints),
            keypoints,
            face_index: None,
        });
    }

    poses.sort_by(|left, right| right.score.total_cmp(&left.score));
    let mut kept: Vec<PoseInstance> = Vec::new();
    for pose in poses {
        if kept
            .iter()
            .any(|other| intersection_over_union(pose.bbox, other.bbox) > NMS_THRESHOLD)
        {
            continue;
        }
        kept.push(pose);
        if kept.len() >= max_persons.max(1) {
            break;
        }
    }
    assign_stable_person_ids(&mut kept);
    Ok(kept)
}

fn pose_reliability(keypoints: &[[f32; 3]; 17]) -> f32 {
    const IMPORTANT: [usize; 9] = [0, 1, 2, 5, 6, 7, 8, 11, 12];
    let visible = IMPORTANT
        .iter()
        .filter(|&&index| keypoints[index][2] >= KEYPOINT_THRESHOLD)
        .count() as f32
        / IMPORTANT.len() as f32;
    let confidence = IMPORTANT
        .iter()
        .map(|&index| keypoints[index][2])
        .sum::<f32>()
        / IMPORTANT.len() as f32;
    (visible * 0.65 + confidence * 0.35).clamp(0.0, 1.0)
}

fn assign_stable_person_ids(poses: &mut [PoseInstance]) {
    poses.sort_by(|left, right| {
        let left_center = (left.bbox[0] + left.bbox[2]) * 0.5;
        let right_center = (right.bbox[0] + right.bbox[2]) * 0.5;
        left_center.total_cmp(&right_center).then_with(|| {
            let left_y = (left.bbox[1] + left.bbox[3]) * 0.5;
            let right_y = (right.bbox[1] + right.bbox[3]) * 0.5;
            left_y.total_cmp(&right_y)
        })
    });
    for (index, pose) in poses.iter_mut().enumerate() {
        pose.person_id = index as u8;
    }
}

pub fn associate_faces(faces: &mut [Face], poses: &mut [PoseInstance]) {
    for face in faces.iter_mut() {
        face.person_id = None;
    }
    for pose in poses.iter_mut() {
        pose.face_index = None;
    }

    let mut candidates = Vec::new();
    for (face_index, face) in faces.iter().enumerate() {
        let face_center = [
            (face.bbox[0] + face.bbox[2]) * 0.5,
            (face.bbox[1] + face.bbox[3]) * 0.5,
        ];
        for (pose_index, pose) in poses.iter().enumerate() {
            let width = (pose.bbox[2] - pose.bbox[0]).max(1.0);
            let height = (pose.bbox[3] - pose.bbox[1]).max(1.0);
            let expanded = [
                pose.bbox[0] - width * 0.12,
                pose.bbox[1] - height * 0.12,
                pose.bbox[2] + width * 0.12,
                pose.bbox[3] + height * 0.04,
            ];
            if face_center[0] < expanded[0]
                || face_center[0] > expanded[2]
                || face_center[1] < expanded[1]
                || face_center[1] > expanded[3]
            {
                continue;
            }
            let head = estimated_head(pose);
            let dx = (face_center[0] - head[0]) / (width * 0.28).max(1.0);
            let dy = (face_center[1] - head[1]) / (height * 0.20).max(1.0);
            let distance = (dx * dx + dy * dy).sqrt();
            let geometry = (1.0 - distance / 2.5).clamp(0.0, 1.0);
            if geometry <= 0.0 {
                continue;
            }
            let size_ratio = ((face.bbox[2] - face.bbox[0]) / width).clamp(0.0, 1.0);
            let score = geometry * 0.65
                + pose.score * 0.15
                + face.score * 0.10
                + (1.0 - ((size_ratio - 0.22).abs() / 0.22).min(1.0)) * 0.10;
            candidates.push((score, face_index, pose_index));
        }
    }
    candidates.sort_by(|left, right| right.0.total_cmp(&left.0));
    let mut face_used = vec![false; faces.len()];
    let mut pose_used = vec![false; poses.len()];
    for (_, face_index, pose_index) in candidates {
        if face_used[face_index] || pose_used[pose_index] {
            continue;
        }
        face_used[face_index] = true;
        pose_used[pose_index] = true;
        faces[face_index].person_id = Some(poses[pose_index].person_id);
        poses[pose_index].face_index = Some(face_index);
        poses[pose_index].reliability *= face_visibility_reliability(&poses[pose_index].keypoints);
    }
}

fn estimated_head(pose: &PoseInstance) -> [f32; 2] {
    let mut sum = [0.0f32; 2];
    let mut weight = 0.0f32;
    for index in 0..=4 {
        let keypoint = pose.keypoints[index];
        if keypoint[2] >= KEYPOINT_THRESHOLD {
            sum[0] += keypoint[0] * keypoint[2];
            sum[1] += keypoint[1] * keypoint[2];
            weight += keypoint[2];
        }
    }
    if weight > 0.0 {
        return [sum[0] / weight, sum[1] / weight];
    }
    let shoulder_x = (pose.keypoints[5][0] + pose.keypoints[6][0]) * 0.5;
    let shoulder_y = (pose.keypoints[5][1] + pose.keypoints[6][1]) * 0.5;
    [
        shoulder_x,
        shoulder_y - (pose.bbox[3] - pose.bbox[1]) * 0.16,
    ]
}

fn face_visibility_reliability(keypoints: &[[f32; 3]; 17]) -> f32 {
    let left = keypoints[1][2].max(keypoints[3][2]);
    let right = keypoints[2][2].max(keypoints[4][2]);
    let symmetry = left.min(right) / left.max(right).max(0.1);
    let head_visible = [0usize, 1, 2, 3, 4]
        .iter()
        .filter(|&&index| keypoints[index][2] >= KEYPOINT_THRESHOLD)
        .count() as f32
        / 5.0;
    (0.35 + symmetry * 0.35 + head_visible * 0.30).clamp(0.25, 1.0)
}

fn intersection_over_union(left: [f32; 4], right: [f32; 4]) -> f32 {
    let x1 = left[0].max(right[0]);
    let y1 = left[1].max(right[1]);
    let x2 = left[2].min(right[2]);
    let y2 = left[3].min(right[3]);
    let intersection = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area = |bbox: [f32; 4]| (bbox[2] - bbox[0]).max(0.0) * (bbox[3] - bbox[1]).max(0.0);
    intersection / (area(left) + area(right) - intersection).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn letterbox() -> Letterbox {
        Letterbox {
            scale: 2.0,
            pad_x: 0.0,
            pad_y: 160.0,
            source_width: 320,
            source_height: 160,
        }
    }

    fn feature_row(cx: f32, score: f32) -> [f32; 56] {
        let mut row = [0.0; 56];
        row[0..5].copy_from_slice(&[cx, 320.0, 100.0, 200.0, score]);
        for index in 0..17 {
            row[5 + index * 3] = cx;
            row[6 + index * 3] = 320.0;
            row[7 + index * 3] = 0.9;
        }
        row
    }

    #[test]
    fn decodes_both_output_orientations_and_letterbox() {
        let row = feature_row(200.0, 0.9);
        let candidate_major = row.to_vec();
        let first = decode_output(&[1, 1, 56], &candidate_major, letterbox()).unwrap();
        assert_eq!(first.len(), 1);
        assert!((first[0].bbox[0] - 75.0).abs() < 0.01);
        assert!((first[0].bbox[1] - 30.0).abs() < 0.01);
        let feature_major = row.to_vec();
        let second = decode_output(&[1, 56, 1], &feature_major, letterbox()).unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(first[0].bbox, second[0].bbox);
    }

    #[test]
    fn nms_and_person_ids_are_stable_left_to_right() {
        let rows = [
            feature_row(500.0, 0.80),
            feature_row(200.0, 0.95),
            feature_row(205.0, 0.85),
        ];
        let data: Vec<f32> = rows.into_iter().flatten().collect();
        let poses = decode_output(&[1, 3, 56], &data, letterbox()).unwrap();
        assert_eq!(poses.len(), 2);
        assert!(poses[0].bbox[0] < poses[1].bbox[0]);
        assert_eq!(poses[0].person_id, 0);
        assert_eq!(poses[1].person_id, 1);
    }

    fn face(bbox: [f32; 4]) -> Face {
        Face {
            bbox,
            score: 0.95,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            skin_tone: [0.7, 0.5, 0.4],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    fn pose(person_id: u8, bbox: [f32; 4], head_x: f32) -> PoseInstance {
        let mut keypoints = [[0.0; 3]; 17];
        for index in 0..17 {
            keypoints[index] = [head_x, bbox[1] + 25.0 + index as f32, 0.9];
        }
        PoseInstance {
            person_id,
            instance_id: None,
            bbox,
            score: 0.9,
            keypoints,
            face_index: None,
            reliability: 1.0,
        }
    }

    #[test]
    fn face_pose_matching_is_one_to_one() {
        let mut faces = vec![
            face([20.0, 15.0, 50.0, 50.0]),
            face([150.0, 15.0, 180.0, 50.0]),
        ];
        let mut poses = vec![
            pose(0, [0.0, 0.0, 100.0, 220.0], 35.0),
            pose(1, [120.0, 0.0, 220.0, 220.0], 165.0),
        ];
        associate_faces(&mut faces, &mut poses);
        assert_eq!(faces[0].person_id, Some(0));
        assert_eq!(faces[1].person_id, Some(1));
        assert_eq!(poses[0].face_index, Some(0));
        assert_eq!(poses[1].face_index, Some(1));
    }

    #[test]
    fn face_pose_matching_handles_reverse_detector_order() {
        let mut faces = vec![
            face([150.0, 15.0, 180.0, 50.0]),
            face([20.0, 15.0, 50.0, 50.0]),
        ];
        let mut poses = vec![
            pose(0, [0.0, 0.0, 100.0, 220.0], 35.0),
            pose(1, [120.0, 0.0, 220.0, 220.0], 165.0),
        ];
        associate_faces(&mut faces, &mut poses);
        assert_eq!(faces[0].person_id, Some(1));
        assert_eq!(faces[1].person_id, Some(0));
        assert_eq!(poses[0].face_index, Some(1));
        assert_eq!(poses[1].face_index, Some(0));
    }

    #[test]
    fn side_face_visibility_reduces_reliability() {
        let mut frontal_faces = vec![face([20.0, 15.0, 50.0, 50.0])];
        let mut frontal = vec![pose(0, [0.0, 0.0, 100.0, 220.0], 35.0)];
        associate_faces(&mut frontal_faces, &mut frontal);
        let mut side_faces = vec![face([20.0, 15.0, 50.0, 50.0])];
        let mut side = vec![pose(0, [0.0, 0.0, 100.0, 220.0], 35.0)];
        side[0].keypoints[2][2] = 0.02;
        side[0].keypoints[4][2] = 0.02;
        associate_faces(&mut side_faces, &mut side);
        assert!(side[0].reliability < frontal[0].reliability * 0.85);
    }
}
