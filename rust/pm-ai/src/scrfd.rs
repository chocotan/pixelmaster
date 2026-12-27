//! SCRFD face detector (insightface) — ONNX CPU inference.
//! Post-process per insightface scrfd.py: strides 8/16/32, distance-decoded
//! bboxes, optional 5-point landmarks, NMS 0.4.

use anyhow::{bail, Context, Result};
use ndarray::Array4;
use ort::session::Session;
use pm_engine::{HalideAiArtifact, HalideAiArtifactPayload};
use pm_render_contract::{AiArtifactKind, TensorDirection, TensorModel};

use crate::{
    anatomy::{
        Face5Keypoint, COCO_HEAD_KEYPOINTS, FACE5_FLAT_FLOATS, FACE5_KEYPOINT_COUNT,
    },
    pose::PoseInstance,
    subject_ranking::rank_faces,
    tensor_boundary::ModelTensorBundle,
    Face,
};

const SCRFD_INPUT_EDGE: u32 = 640;
const SCRFD_STRIDES: [u32; 3] = [8, 16, 32];
const SCRFD_STRIDE: u32 = 32;
const SCRFD_NUM_FPN_LEVELS: usize = SCRFD_STRIDES.len();
const SCRFD_ANCHORS_PER_CELL: usize = 2;
const SCRFD_SCORE_CHANNELS: usize = 1;
const SCRFD_BBOX_CHANNELS: usize = 4;
const SCRFD_KPS_CHANNELS: usize = FACE5_FLAT_FLOATS;
const SCRFD_PIXEL_MEAN: f32 = 127.5;
const SCRFD_PIXEL_SCALE: f32 = 128.0;
const SCORE_THRESH: f32 = 0.5;
const FALLBACK_SCORE_THRESH: f32 = 0.35;
const FALLBACK_SCALE_FACTOR: f32 = 0.5;
const LARGE_FACE_MIN_RATIO: f32 = 0.38;
const FALLBACK_KEEP_MIN_RATIO: f32 = 0.35;
const NMS_THRESH: f32 = 0.4;

/// Global dark-proxy boost triggers strictly when detection-proxy luma `p93 < 0.35`.
pub const DARK_PROXY_P93_THRESH: f32 = 0.35;
/// Local pose-head crop dark boost triggers strictly when crop luma `p93 < 0.40`.
pub const DARK_CROP_P93_THRESH: f32 = 0.40;
const DARK_PROXY_MAX_GAIN: f32 = 4.0;
const DARK_PROXY_RAMP_SPAN: f32 = 0.08;

/// Secondary pose-head crop SCRFD fallback safety gates (prevents bokeh bystander promotion).
const POSE_HEAD_MIN_SCORE: f32 = 0.45;
const POSE_HEAD_KP_THRESH: f32 = 0.35;
const POSE_HEAD_MIN_KPS: usize = 2;
const POSE_HEAD_MIN_AREA_FRAC: f32 = 0.02;
const POSE_HEAD_MIN_REL_AREA: f32 = 0.15;
const POSE_HEAD_MIN_FACE_PX: f32 = 24.0;
const POSE_HEAD_MIN_FACE_RATIO: f32 = 0.022;
const POSE_HEAD_MIN_CROP_SIDE: u32 = 24;

/// Fast strided luma 93rd percentile (`[0.0, 1.0]`) on an RGB8 detection proxy.
/// Runs in `< 0.5 ms` and never mutates image pixels.
pub fn proxy_luma_p93(img: &image::RgbImage) -> f32 {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return 1.0;
    }
    let step = (w.min(h) / 256).max(1) as usize;
    let raw = img.as_raw();
    let stride = w as usize * 3;
    let mut hist = [0u32; 256];
    let mut total = 0u32;
    let mut y = 0usize;
    while y < h as usize {
        let row = &raw[y * stride..(y + 1) * stride];
        let mut x = 0usize;
        while x < w as usize {
            let off = x * 3;
            let luma = (77u32 * u32::from(row[off])
                + 150u32 * u32::from(row[off + 1])
                + 29u32 * u32::from(row[off + 2]))
                >> 8;
            hist[luma.min(255) as usize] += 1;
            total += 1;
            x += step;
        }
        y += step;
    }
    if total == 0 {
        return 1.0;
    }
    let target = ((total as f64) * 0.93).ceil() as u32;
    let mut acc = 0u32;
    for (bin, &count) in hist.iter().enumerate() {
        acc += count;
        if acc >= target {
            return bin as f32 / 255.0;
        }
    }
    1.0
}

/// Smooth hyperbolic gain `g ∈ [1.0, 4.0]` for dark detection proxies (`p93 < thresh`).
/// Returns `1.0` (exact no-op) for all normally lit proxies (`p93 >= thresh`).
pub fn dark_boost_gain(p93: f32, thresh: f32) -> f32 {
    if !p93.is_finite() || p93 >= thresh {
        return 1.0;
    }
    let g_target = ((1.0 - p93) / p93.max(0.02)).clamp(1.0, DARK_PROXY_MAX_GAIN);
    let ramp = ((thresh - p93) / DARK_PROXY_RAMP_SPAN).clamp(0.0, 1.0);
    1.0 + (g_target - 1.0) * ramp
}

/// Build a 256-entry monotonic hyperbolic tone-lift LUT `y = g*x / (1 + (g-1)*x)`.
pub fn build_hyperbolic_lut(gain: f32) -> [u8; 256] {
    let g = gain.clamp(1.0, DARK_PROXY_MAX_GAIN);
    std::array::from_fn(|i| {
        let x = i as f32 / 255.0;
        let y = (g * x) / (1.0 + (g - 1.0) * x);
        (y * 255.0).round().clamp(0.0, 255.0) as u8
    })
}

/// Apply hyperbolic lift to a standalone RGB8 copy (detection/QA visualization only).
pub fn apply_hyperbolic_boost(img: &image::RgbImage, gain: f32) -> image::RgbImage {
    if !gain.is_finite() || gain <= 1.001 {
        return img.clone();
    }
    let lut = build_hyperbolic_lut(gain);
    let mut out = img.as_raw().clone();
    for byte in &mut out {
        *byte = lut[*byte as usize];
    }
    image::RgbImage::from_raw(img.width(), img.height(), out)
        .expect("hyperbolic boost buffer extent matches source")
}

struct PoseHeadCrop {
    x1: u32,
    y1: u32,
    w: u32,
    h: u32,
    head_center: [f32; 2],
    side: f32,
}

fn pose_head_rescue_crops(poses: &[PoseInstance], img_w: u32, img_h: u32) -> Vec<PoseHeadCrop> {
    if poses.is_empty() || img_w < POSE_HEAD_MIN_CROP_SIDE || img_h < POSE_HEAD_MIN_CROP_SIDE {
        return Vec::new();
    }
    let w = img_w as f32;
    let h = img_h as f32;
    let img_area = (w * h).max(1.0);
    let min_dim = w.min(h);
    let area_of = |p: &PoseInstance| {
        (p.bbox[2] - p.bbox[0]).max(0.0) * (p.bbox[3] - p.bbox[1]).max(0.0)
    };
    let max_area = poses.iter().map(area_of).fold(0.0f32, f32::max).max(1.0);
    let mut crops = Vec::new();
    for pose in poses {
        if pose.face_index.is_some() || pose.score < POSE_HEAD_MIN_SCORE {
            continue;
        }
        let area = area_of(pose);
        if poses.len() > 1
            && (area / img_area < POSE_HEAD_MIN_AREA_FRAC
                || area / max_area < POSE_HEAD_MIN_REL_AREA)
        {
            continue;
        }
        let mut xs = [0.0f32; 5];
        let mut ys = [0.0f32; 5];
        let mut count = 0usize;
        for kp in COCO_HEAD_KEYPOINTS {
            let p = pose.keypoints[kp as usize];
            if p[2] >= POSE_HEAD_KP_THRESH && p[0].is_finite() && p[1].is_finite() {
                xs[count] = p[0];
                ys[count] = p[1];
                count += 1;
            }
        }
        if count < POSE_HEAD_MIN_KPS {
            continue;
        }
        let (mut min_x, mut max_x, mut sum_x) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f32);
        let (mut min_y, mut max_y, mut sum_y) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f32);
        for i in 0..count {
            min_x = min_x.min(xs[i]);
            max_x = max_x.max(xs[i]);
            sum_x += xs[i];
            min_y = min_y.min(ys[i]);
            max_y = max_y.max(ys[i]);
            sum_y += ys[i];
        }
        let cx = sum_x / count as f32;
        let cy = sum_y / count as f32;
        let kp_span = (max_x - min_x).max(max_y - min_y);
        let bw = (pose.bbox[2] - pose.bbox[0]).max(1.0);
        let bh = (pose.bbox[3] - pose.bbox[1]).max(1.0);
        let side = (kp_span * 3.2)
            .max(bw.min(bh) * 0.42)
            .max(96.0)
            .min(min_dim);
        let x1 = (cx - side * 0.5).round().clamp(0.0, w - 1.0) as u32;
        let y1 = (cy - side * 0.5).round().clamp(0.0, h - 1.0) as u32;
        let x2 = (cx + side * 0.5).round().clamp((x1 + 1) as f32, w) as u32;
        let y2 = (cy + side * 0.5).round().clamp((y1 + 1) as f32, h) as u32;
        let cw = x2.saturating_sub(x1);
        let ch = y2.saturating_sub(y1);
        if cw >= POSE_HEAD_MIN_CROP_SIDE && ch >= POSE_HEAD_MIN_CROP_SIDE {
            crops.push(PoseHeadCrop {
                x1,
                y1,
                w: cw,
                h: ch,
                head_center: [cx, cy],
                side,
            });
        }
    }
    crops
}

/// Fast zero-model check before acquiring the SCRFD session inside the `people` DAG node.
pub(crate) fn has_pose_head_rescue_candidate(poses: &[PoseInstance], img_w: u32, img_h: u32) -> bool {
    !pose_head_rescue_crops(poses, img_w, img_h).is_empty()
}

#[derive(Clone, Copy, Debug)]
pub struct ScrfdDecodeGeometry {
    pub prepared_width: u32,
    pub prepared_height: u32,
    pub source_width: u32,
    pub source_height: u32,
    /// Row-major affine from prepared-model pixel coordinates to source pixels.
    pub source_from_prepared: [f32; 6],
}

impl ScrfdDecodeGeometry {
    pub fn halide_letterbox(source_width: u32, source_height: u32) -> Result<Self> {
        if source_width == 0 || source_height == 0 {
            bail!("SCRFD source extent must be non-zero");
        }
        let scale = (SCRFD_INPUT_EDGE as f32 / source_width as f32)
            .min(SCRFD_INPUT_EDGE as f32 / source_height as f32);
        let scaled_width =
            ((source_width as f32 * scale + 0.5).floor() as u32).clamp(1, SCRFD_INPUT_EDGE);
        let scaled_height =
            ((source_height as f32 * scale + 0.5).floor() as u32).clamp(1, SCRFD_INPUT_EDGE);
        let offset_x = (SCRFD_INPUT_EDGE - scaled_width) / 2;
        let offset_y = (SCRFD_INPUT_EDGE - scaled_height) / 2;
        let scale_x = source_width as f32 / scaled_width as f32;
        let scale_y = source_height as f32 / scaled_height as f32;
        Ok(Self {
            prepared_width: SCRFD_INPUT_EDGE,
            prepared_height: SCRFD_INPUT_EDGE,
            source_width,
            source_height,
            source_from_prepared: [
                scale_x,
                0.0,
                -(offset_x as f32) * scale_x,
                0.0,
                scale_y,
                -(offset_y as f32) * scale_y,
            ],
        })
    }

    fn validate(self) -> Result<Self> {
        if self.prepared_width == 0
            || self.prepared_height == 0
            || self.source_width == 0
            || self.source_height == 0
            || !self.prepared_width.is_multiple_of(SCRFD_STRIDE)
            || !self.prepared_height.is_multiple_of(SCRFD_STRIDE)
            || self
                .source_from_prepared
                .iter()
                .any(|value| !value.is_finite())
        {
            bail!("SCRFD decode geometry is invalid");
        }
        Ok(self)
    }

    fn source_point(self, x: f32, y: f32) -> [f32; 2] {
        [
            self.source_from_prepared[0] * x
                + self.source_from_prepared[1] * y
                + self.source_from_prepared[2],
            self.source_from_prepared[3] * x
                + self.source_from_prepared[4] * y
                + self.source_from_prepared[5],
        ]
    }
}

struct ScrfdTensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}

pub struct Scrfd {
    session: Session,
    max_observed_canvas: (u32, u32),
}

impl Scrfd {
    pub(crate) fn from_session(session: Session) -> Self {
        Self {
            session,
            max_observed_canvas: (0, 0),
        }
    }

    pub(crate) fn session(&self) -> &Session {
        &self.session
    }

    pub(crate) fn covered_worst_case_canvas(&self) -> bool {
        self.max_observed_canvas.0 >= SCRFD_INPUT_EDGE
            && self.max_observed_canvas.1 >= SCRFD_INPUT_EDGE
    }

    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Ok(Self::from_session(session))
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session_cpu(model_path)?;
        Ok(Self::from_session(session))
    }

    /// Detect faces in an RGB image. Returns boxes in original-image pixels.
    ///
    /// For severely dark proxies (`p93 < 0.35`), runs an additional detection pass using a
    /// monotonic hyperbolic lift (`g <= 4.0`, detection-only — never mutates render pixels)
    /// and merges results via NMS to maximize dark/backlit recall with zero regressions.
    pub fn detect(&mut self, img: &image::RgbImage) -> Result<Vec<Face>> {
        let mut faces = self.detect_with_lut(img, None)?;
        let p93 = proxy_luma_p93(img);
        let gain = dark_boost_gain(p93, DARK_PROXY_P93_THRESH);
        if gain > 1.01 {
            let lut = build_hyperbolic_lut(gain);
            let boosted = self.detect_with_lut(img, Some(&lut))?;
            if !boosted.is_empty() {
                faces.extend(boosted);
                faces = nms(faces, NMS_THRESH);
            }
        }
        rank_faces(&mut faces);
        Ok(faces)
    }

    /// Raw baseline detection without dark-proxy boost (useful for A/B diagnostics).
    pub fn detect_raw_unboosted(&mut self, img: &image::RgbImage) -> Result<Vec<Face>> {
        let mut faces = self.detect_with_lut(img, None)?;
        rank_faces(&mut faces);
        Ok(faces)
    }

    fn detect_with_lut(
        &mut self,
        img: &image::RgbImage,
        lut: Option<&[u8; 256]>,
    ) -> Result<Vec<Face>> {
        let mut faces = self.detect_at_scale_with_lut(img, 1.0, SCORE_THRESH, lut)?;
        let min_dim = (img.width().min(img.height()) as f32).max(1.0);
        let has_large_face = faces.iter().any(|f| {
            let bw = (f.bbox[2] - f.bbox[0]).max(0.0);
            let bh = (f.bbox[3] - f.bbox[1]).max(0.0);
            bw.max(bh) >= min_dim * LARGE_FACE_MIN_RATIO
        });
        if faces.is_empty() || !has_large_face {
            // Fallback for tight close-up headshots where a face fills >70% of the 640x640 input
            // (exceeding SCRFD's largest stride-32 anchor receptive field): shrink into a centered
            // 50%-scale padded canvas so large close-up faces land in the optimal anchor range.
            // Also runs when only small background passersby were detected at 1.0x, merging any
            // newly discovered large foreground face via NMS.
            let thresh = if faces.is_empty() {
                FALLBACK_SCORE_THRESH
            } else {
                SCORE_THRESH
            };
            let extra = self.detect_at_scale_with_lut(img, FALLBACK_SCALE_FACTOR, thresh, lut)?;
            let keep_min_span = if faces.is_empty() {
                0.0
            } else {
                min_dim * FALLBACK_KEEP_MIN_RATIO
            };
            let mut merged = false;
            for f in extra {
                let bw = (f.bbox[2] - f.bbox[0]).max(0.0);
                let bh = (f.bbox[3] - f.bbox[1]).max(0.0);
                if bw.max(bh) >= keep_min_span {
                    faces.push(f);
                    merged = true;
                }
            }
            if merged {
                faces = nms(faces, NMS_THRESH);
            }
        }
        Ok(faces)
    }

    /// Secondary pose-head crop SCRFD fallback: ONLY runs on salient unmatched poses
    /// (`score >= 0.45`, visible head keypoints) with crop-local dark boost (`crop p93 < 0.40`),
    /// strict `score >= 0.50`, minimum face size, head-proximity validation, and NMS/IoU dedup.
    pub fn detect_pose_head_fallback(
        &mut self,
        img: &image::RgbImage,
        poses: &[PoseInstance],
        existing_faces: &[Face],
    ) -> Result<Vec<Face>> {
        let crops = pose_head_rescue_crops(poses, img.width(), img.height());
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let min_dim = (img.width().min(img.height()) as f32).max(1.0);
        let min_face_px = POSE_HEAD_MIN_FACE_PX.max(min_dim * POSE_HEAD_MIN_FACE_RATIO);
        let mut added: Vec<Face> = Vec::new();
        for hc in crops {
            let crop = image::imageops::crop_imm(img, hc.x1, hc.y1, hc.w, hc.h).to_image();
            let crop_p93 = proxy_luma_p93(&crop);
            let crop_gain = dark_boost_gain(crop_p93, DARK_CROP_P93_THRESH);
            let mut cands = self.detect_at_scale_with_lut(&crop, 1.0, SCORE_THRESH, None)?;
            if crop_gain > 1.01 {
                let lut = build_hyperbolic_lut(crop_gain);
                let boosted =
                    self.detect_at_scale_with_lut(&crop, 1.0, SCORE_THRESH, Some(&lut))?;
                if !boosted.is_empty() {
                    cands.extend(boosted);
                    cands = nms(cands, NMS_THRESH);
                }
            }
            for mut face in cands {
                if face.score < SCORE_THRESH {
                    continue;
                }
                for point in face
                    .bbox
                    .chunks_exact_mut(2)
                    .chain(face.kps.iter_mut().map(|k| k.as_mut_slice()))
                {
                    point[0] += hc.x1 as f32;
                    point[1] += hc.y1 as f32;
                }
                let fw = (face.bbox[2] - face.bbox[0]).max(0.0);
                let fh = (face.bbox[3] - face.bbox[1]).max(0.0);
                if fw.min(fh) < min_face_px {
                    continue;
                }
                let fcx = (face.bbox[0] + face.bbox[2]) * 0.5;
                let fcy = (face.bbox[1] + face.bbox[3]) * 0.5;
                let max_offset = hc.side * 0.35;
                if (fcx - hc.head_center[0]).abs() > max_offset
                    || (fcy - hc.head_center[1]).abs() > max_offset
                {
                    continue;
                }
                if existing_faces
                    .iter()
                    .chain(added.iter())
                    .all(|other| iou(&face.bbox, &other.bbox) < NMS_THRESH)
                {
                    added.push(face);
                }
            }
        }
        Ok(added)
    }

    /// One crop, one inference (with optional dark-crop boost). Do not enter full-frame multiscale fallback.
    pub(crate) fn detect_head(
        &mut self,
        img: &image::RgbImage,
        [l, t, r, b]: [f32; 4],
    ) -> Result<Vec<Face>> {
        let (x, y) = (l.floor() as u32, t.floor() as u32);
        let w = (r.ceil() as u32).min(img.width()).saturating_sub(x);
        let h = ((t + 0.35 * (b - t)).ceil() as u32)
            .min(img.height())
            .saturating_sub(y);
        if w == 0 || h == 0 {
            return Ok(Vec::new());
        }
        let crop = image::imageops::crop_imm(img, x, y, w, h).to_image();
        let crop_p93 = proxy_luma_p93(&crop);
        let crop_gain = dark_boost_gain(crop_p93, DARK_CROP_P93_THRESH);
        let mut faces = self.detect_at_scale_with_lut(&crop, 1.0, SCORE_THRESH, None)?;
        if crop_gain > 1.01 {
            let lut = build_hyperbolic_lut(crop_gain);
            let boosted = self.detect_at_scale_with_lut(&crop, 1.0, SCORE_THRESH, Some(&lut))?;
            if !boosted.is_empty() {
                faces.extend(boosted);
                faces = nms(faces, NMS_THRESH);
            }
        }
        for f in &mut faces {
            for point in f
                .bbox
                .chunks_exact_mut(2)
                .chain(f.kps.iter_mut().map(|k| k.as_mut_slice()))
            {
                point[0] += x as f32;
                point[1] += y as f32;
            }
        }
        Ok(faces)
    }

    fn detect_at_scale_with_lut(
        &mut self,
        img: &image::RgbImage,
        scale_factor: f32,
        score_thresh: f32,
        lut: Option<&[u8; 256]>,
    ) -> Result<Vec<Face>> {
        let (w, h) = (img.width() as f32, img.height() as f32);
        let max_side = SCRFD_INPUT_EDGE as f32 * scale_factor;
        let ratio = (max_side / w).min(max_side / h).min(1.0);
        let nw = ((w * ratio) as u32).max(1);
        let nh = ((h * ratio) as u32).max(1);
        let resized = crate::area_resize::resize_rgb8(img.dimensions(), (nw, nh), |x, y| {
            let p = img.get_pixel(x as u32, y as u32).0;
            match lut {
                Some(table) => [
                    f32::from(table[p[0] as usize]),
                    f32::from(table[p[1] as usize]),
                    f32::from(table[p[2] as usize]),
                ],
                None => p.map(f32::from),
            }
        });
        let (pw, ph, ox, oy) = if scale_factor < 0.999 {
            (
                SCRFD_INPUT_EDGE,
                SCRFD_INPUT_EDGE,
                (SCRFD_INPUT_EDGE - nw) / 2,
                (SCRFD_INPUT_EDGE - nh) / 2,
            )
        } else {
            (
                nw.div_ceil(SCRFD_STRIDE) * SCRFD_STRIDE,
                nh.div_ceil(SCRFD_STRIDE) * SCRFD_STRIDE,
                0,
                0,
            )
        };
        self.max_observed_canvas.0 = self.max_observed_canvas.0.max(pw);
        self.max_observed_canvas.1 = self.max_observed_canvas.1.max(ph);

        let mut input = Array4::<f32>::zeros((1, 3, ph as usize, pw as usize));
        for y in 0..nh {
            for x in 0..nw {
                let p = resized.get_pixel(x, y);
                // (x - 127.5) / 128, RGB order (insightface feeds RGB)
                input[[0, 0, (oy + y) as usize, (ox + x) as usize]] =
                    (p[0] as f32 - SCRFD_PIXEL_MEAN) / SCRFD_PIXEL_SCALE;
                input[[0, 1, (oy + y) as usize, (ox + x) as usize]] =
                    (p[1] as f32 - SCRFD_PIXEL_MEAN) / SCRFD_PIXEL_SCALE;
                input[[0, 2, (oy + y) as usize, (ox + x) as usize]] =
                    (p[2] as f32 - SCRFD_PIXEL_MEAN) / SCRFD_PIXEL_SCALE;
            }
        }

        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let tensors = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![value],
            |e| anyhow::anyhow!("run: {e:?}"),
            |outputs| {
                outputs
                    .iter()
                    .map(|(_, value)| {
                        let (shape, data) = value
                            .try_extract_tensor::<f32>()
                            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                        Ok(ScrfdTensor {
                            shape: shape.iter().map(|dimension| *dimension as usize).collect(),
                            values: data.to_vec(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            },
        )?;
        let inverse_ratio = 1.0 / ratio;
        decode_scrfd_outputs_with_thresh(
            &tensors,
            ScrfdDecodeGeometry {
                prepared_width: pw,
                prepared_height: ph,
                source_width: w as u32,
                source_height: h as u32,
                source_from_prepared: [
                    inverse_ratio,
                    0.0,
                    -(ox as f32) * inverse_ratio,
                    0.0,
                    inverse_ratio,
                    -(oy as f32) * inverse_ratio,
                ],
            },
            score_thresh,
        )
    }
}

pub fn decode_halide_artifact(
    artifact: HalideAiArtifact,
    geometry: ScrfdDecodeGeometry,
) -> Result<Vec<Face>> {
    if artifact.descriptor.kind != AiArtifactKind::DetectionTensors
        || artifact.descriptor.transaction.model != TensorModel::Scrfd
    {
        bail!("Halide artifact is not an SCRFD tensor result");
    }
    let request_id = artifact.descriptor.transaction.request_id;
    let mapping = match artifact.payload {
        HalideAiArtifactPayload::Tensor(mapping) => mapping,
        HalideAiArtifactPayload::Mapping(_) => {
            bail!("SCRFD artifact payload is not a tensor bundle")
        }
    };
    let mut slots = mapping.descriptor().slots.clone();
    slots.sort_by_key(|slot| slot.slot);
    let bundle = ModelTensorBundle::from_mapping(mapping);
    let tensors = slots
        .iter()
        .map(|slot| {
            let view = bundle.f32(
                TensorModel::Scrfd,
                TensorDirection::Output,
                request_id,
                slot.slot,
            )?;
            Ok(ScrfdTensor {
                shape: view.shape().to_vec(),
                values: view.iter().copied().collect(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    decode_scrfd_outputs(&tensors, geometry)
}

fn decode_scrfd_outputs(
    tensors: &[ScrfdTensor],
    geometry: ScrfdDecodeGeometry,
) -> Result<Vec<Face>> {
    let mut faces = decode_scrfd_outputs_with_thresh(tensors, geometry, SCORE_THRESH)?;
    rank_faces(&mut faces);
    Ok(faces)
}

fn decode_scrfd_outputs_with_thresh(
    tensors: &[ScrfdTensor],
    geometry: ScrfdDecodeGeometry,
    score_thresh: f32,
) -> Result<Vec<Face>> {
    let geometry = geometry.validate()?;
    let mut scores = Vec::new();
    let mut bboxes = Vec::new();
    let mut keypoints = Vec::new();
    for tensor in tensors {
        match tensor.shape.last().copied().unwrap_or(0) {
            SCRFD_SCORE_CHANNELS => scores.push(&tensor.values),
            SCRFD_BBOX_CHANNELS => bboxes.push(&tensor.values),
            SCRFD_KPS_CHANNELS => keypoints.push(&tensor.values),
            _ => {}
        }
    }
    anyhow::ensure!(
        scores.len() == SCRFD_NUM_FPN_LEVELS && bboxes.len() == SCRFD_NUM_FPN_LEVELS,
        "unexpected SCRFD outputs"
    );

    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(scores[index].len()));
    let mut faces = Vec::new();
    for (rank, &score_index) in order.iter().enumerate() {
        let stride = SCRFD_STRIDES[rank];
        let feature_height = (geometry.prepared_height / stride) as usize;
        let feature_width = (geometry.prepared_width / stride) as usize;
        let score = scores[score_index];
        anyhow::ensure!(
            score.len() == feature_width * feature_height * SCRFD_ANCHORS_PER_CELL,
            "SCRFD score tensor does not match its stride geometry"
        );
        let bbox = bboxes
            .iter()
            .find(|candidate| candidate.len() == score.len() * SCRFD_BBOX_CHANNELS)
            .context("bbox tensor mismatch")?;
        let points = keypoints
            .iter()
            .find(|candidate| candidate.len() == score.len() * SCRFD_KPS_CHANNELS);
        anyhow::ensure!(
            score.iter().chain(bbox.iter()).all(|v| v.is_finite())
                && points.is_none_or(|p| p.iter().all(|v| v.is_finite())),
            "non-finite SCRFD output at stride {stride}"
        );
        for anchor_y in 0..feature_height {
            for anchor_x in 0..feature_width {
                for anchor in 0..SCRFD_ANCHORS_PER_CELL {
                    let index =
                        (anchor_y * feature_width + anchor_x) * SCRFD_ANCHORS_PER_CELL + anchor;
                    let confidence = score[index];
                    if confidence < score_thresh {
                        continue;
                    }
                    // SCRFD regresses from integer grid origins, not cell centers.
                    let center_x = anchor_x as f32 * stride as f32;
                    let center_y = anchor_y as f32 * stride as f32;
                    let bbox_base = index * SCRFD_BBOX_CHANNELS;
                    let distance = &bbox[bbox_base..bbox_base + SCRFD_BBOX_CHANNELS];
                    let prepared_box = [
                        center_x - distance[0] * stride as f32,
                        center_y - distance[1] * stride as f32,
                        center_x + distance[2] * stride as f32,
                        center_y + distance[3] * stride as f32,
                    ];
                    let corners = [
                        geometry.source_point(prepared_box[0], prepared_box[1]),
                        geometry.source_point(prepared_box[2], prepared_box[1]),
                        geometry.source_point(prepared_box[0], prepared_box[3]),
                        geometry.source_point(prepared_box[2], prepared_box[3]),
                    ];
                    let mut x_min = f32::INFINITY;
                    let mut y_min = f32::INFINITY;
                    let mut x_max = f32::NEG_INFINITY;
                    let mut y_max = f32::NEG_INFINITY;
                    for [x, y] in corners {
                        x_min = x_min.min(x);
                        y_min = y_min.min(y);
                        x_max = x_max.max(x);
                        y_max = y_max.max(y);
                    }
                    let mut kps = [[0.0f32; 2]; FACE5_KEYPOINT_COUNT];
                    if let Some(points) = points {
                        let kp_base = index * SCRFD_KPS_CHANNELS;
                        for kp in Face5Keypoint::ALL {
                            let point = kp as usize;
                            kps[point] = geometry.source_point(
                                center_x + points[kp_base + point * 2] * stride as f32,
                                center_y + points[kp_base + point * 2 + 1] * stride as f32,
                            );
                        }
                    }
                    let bbox = [
                        x_min.clamp(0.0, geometry.source_width as f32),
                        y_min.clamp(0.0, geometry.source_height as f32),
                        x_max.clamp(0.0, geometry.source_width as f32),
                        y_max.clamp(0.0, geometry.source_height as f32),
                    ];
                    if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
                        continue;
                    }
                    faces.push(Face {
                        bbox,
                        score: confidence,
                        kps,
                        landmarks: Vec::new(),
                        landmarks_194: None,
                        visibility_142: None,
                        pose_euler: None,
                        skin_tone: [0.0; 3],
                        regions: None,
                        person_id: None,
                        instance_id: None,
                    });
                }
            }
        }
    }
    Ok(nms(faces, NMS_THRESH))
}

mod executor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_grid_origins_and_keypoints_map_to_the_same_source_pixels() {
        for (rank, expected) in [
            (0, [160.0, 240.0]),
            (1, [320.0, 480.0]),
            (2, [640.0, 960.0]),
        ] {
            let mut tensors = Vec::new();
            for (level, stride) in [8usize, 16, 32].into_iter().enumerate() {
                let side = 128 / stride;
                let count = side * side * 2;
                let index = (3 * side + 2) * 2 + 1;
                let mut scores = vec![0.0; count];
                if level == rank {
                    scores[index] = 0.9;
                }
                let mut boxes = vec![0.0; count * 4];
                boxes[index * 4..index * 4 + 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
                let mut points = vec![0.0; count * 10];
                points[index * 10..index * 10 + 10]
                    .copy_from_slice(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0]);
                tensors.push(ScrfdTensor {
                    shape: vec![1, count, 1],
                    values: scores,
                });
                tensors.push(ScrfdTensor {
                    shape: vec![1, count, 4],
                    values: boxes,
                });
                tensors.push(ScrfdTensor {
                    shape: vec![1, count, 10],
                    values: points,
                });
            }
            let faces = decode_scrfd_outputs(
                &tensors,
                ScrfdDecodeGeometry {
                    prepared_width: 128,
                    prepared_height: 128,
                    source_width: 1280,
                    source_height: 1280,
                    source_from_prepared: [10.0, 0.0, 0.0, 0.0, 10.0, 0.0],
                },
            )
            .unwrap();
            assert_eq!(faces.len(), 1);
            assert_eq!(
                faces[0].kps[0],
                expected,
                "stride {} grid starts at zero",
                [8, 16, 32][rank]
            );
            let step = [80.0, 160.0, 320.0][rank];
            assert_eq!(
                faces[0].bbox,
                [
                    expected[0] - step,
                    expected[1] - step,
                    expected[0] + step,
                    expected[1] + step
                ]
            );
            assert_eq!(faces[0].kps[1], [expected[0] + step, expected[1]]);
            assert_eq!(faces[0].kps[2], [expected[0], expected[1] + step]);
        }
    }
}

fn nms(mut faces: Vec<Face>, thresh: f32) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Face> = Vec::new();
    'outer: for f in faces {
        for k in &keep {
            if iou(&f.bbox, &k.bbox) > thresh {
                continue 'outer;
            }
        }
        keep.push(f);
    }
    keep
}

pub(crate) fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area = |r: &[f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    inter / (area(a) + area(b) - inter).max(1e-6)
}
