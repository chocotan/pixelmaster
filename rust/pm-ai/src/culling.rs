//! Offline AI Smart Culling Engine.
//!
//! Reuses existing local ONNX models (`scrfd_2.5g_bnkps.onnx` + `pm_landmark_142.onnx`)
//! running strictly on CPU so batch culling consumes zero GPU VRAM and never interferes
//! with active GPU workloads.
//!
//! Pipeline stages per image:
//! 1. Prominent face detection (SCRFD) & facial landmark regression (Stage-1 142-pt).
//! 2. Roll-normalized Eye Aspect Ratio (EAR) blink / closed-eye detection (visibility & yaw gated)
//!    plus expression cues (smile score, mouth openness) and face exposure evaluation.
//! 3. Scale- and contrast-normalized Eye-ROI focus sharpness (Tenengrad + Laplacian high-frequency
//!    ratio), falling back to central subject tiles when no face is present so shallow-DOF bokeh
//!    backgrounds never penalize sharp portraits.
//! 4. Fast perceptual visual fingerprint (64-bit dHash + 64-bit aHash + 96-dim spatial HSV
//!    histogram) combined with EXIF capture timestamp for burst clustering & best-pick ranking.

use std::path::Path;

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;
use serde::{Deserialize, Serialize};

use crate::{
    anatomy::lm194,
    model_paths,
    scrfd::Scrfd,
    session::{pm_session_cpu, SessionRunExt},
    Face,
};

const STAGE1_SIZE: u32 = 192;
const STAGE1_BBOX_SCALE: f32 = 1.48;
const STAGE1_MIN_BASE_SIDE: f32 = 8.0;
const POSE_EULER_CLAMP_DEG: f32 = 90.0;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

const HSV_H_BINS: usize = 12;
const HSV_S_BINS: usize = 6;
const HSV_V_BINS: usize = 6;
const HSV_QUAD_BINS: usize = HSV_H_BINS + HSV_S_BINS + HSV_V_BINS;
const HSV_DESC_DIM: usize = HSV_QUAD_BINS * 4;

/// High-level culling classification for a photo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CullingStatus {
    Pick,
    Normal,
    Review,
    Reject,
}

/// Specific quality / deduplication flags explaining a culling verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CullingReason {
    ClosedEye,
    Blurry,
    DuplicateSuboptimal,
}

/// Tunable thresholds for offline AI culling and burst clustering.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CullingConfig {
    /// Minimum EAR for any single visible non-foreshortened eye before flagging closed-eye.
    pub ear_single_eye_threshold: f32,
    /// Minimum mean EAR across both visible eyes before flagging closed-eye.
    pub ear_both_eyes_threshold: f32,
    /// Minimum average landmark visibility (`0..1`) required to evaluate an eye.
    pub min_eye_visibility: f32,
    /// Maximum absolute head yaw (degrees) for reliable blink evaluation.
    pub max_eye_yaw_deg: f32,
    /// Focus score (`0..100`) below which a photo is flagged as blurry.
    pub blur_focus_threshold: f32,
    /// Overall quality score (`0..100`) at or above which a clean singleton qualifies as Pick.
    pub pick_score_threshold: f32,
    /// Maximum prominent faces evaluated per photo.
    pub max_faces_per_photo: usize,
    /// Minimum face area relative to the largest detected face to be treated as prominent.
    pub prominent_face_area_ratio: f32,
    /// Maximum capture time gap (seconds) for burst clustering when EXIF timestamps exist.
    pub burst_max_time_gap_secs: f64,
    /// Minimum spatial HSV histogram cosine similarity for burst clustering.
    pub burst_min_color_cosine: f32,
    /// Maximum perceptual hash Hamming distance (out of 64 bits) for burst clustering.
    pub burst_max_hash_hamming: u32,
}

impl Default for CullingConfig {
    fn default() -> Self {
        Self {
            ear_single_eye_threshold: 0.155,
            ear_both_eyes_threshold: 0.185,
            min_eye_visibility: 0.45,
            max_eye_yaw_deg: 42.0,
            blur_focus_threshold: 45.0,
            pick_score_threshold: 70.0,
            max_faces_per_photo: 6,
            prominent_face_area_ratio: 0.20,
            burst_max_time_gap_secs: 8.0,
            burst_min_color_cosine: 0.86,
            burst_max_hash_hamming: 18,
        }
    }
}

/// Per-face metrics extracted during culling analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FaceCullingMetrics {
    /// Normalized `[x1, y1, x2, y2]` bounding box in `0..1` image coordinates.
    pub bbox_norm: [f32; 4],
    pub confidence: f32,
    pub left_ear: f32,
    pub right_ear: f32,
    pub min_ear: f32,
    pub left_eye_vis: f32,
    pub right_eye_vis: f32,
    pub eyes_closed: bool,
    pub eye_focus_score: f32,
    pub smile_score: f32,
    pub mouth_open_ratio: f32,
    pub pose_euler: Option<[f32; 3]>,
    pub face_exposure_score: f32,
}

/// Compact visual fingerprint for fast burst clustering without neural embeddings.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct VisualFingerprint {
    /// 64-bit horizontal gradient difference hash (9x8 grayscale).
    pub dhash64: u64,
    /// 64-bit structural average hash (8x8 grayscale).
    pub ahash64: u64,
    /// 96-dim L2-normalized 2x2-quadrant HSV histogram (`4 * (12H + 6S + 6V)`).
    pub hsv_hist: Vec<f32>,
}

impl VisualFingerprint {
    /// Compute Hamming distance on `dhash64` (`0..=64`).
    #[inline]
    pub fn dhash_distance(&self, other: &Self) -> u32 {
        (self.dhash64 ^ other.dhash64).count_ones()
    }

    /// Compute Hamming distance on `ahash64` (`0..=64`).
    #[inline]
    pub fn ahash_distance(&self, other: &Self) -> u32 {
        (self.ahash64 ^ other.ahash64).count_ones()
    }

    /// Compute cosine similarity of the L2-normalized spatial HSV histograms (`0..=1`).
    #[inline]
    pub fn hsv_cosine(&self, other: &Self) -> f32 {
        if self.hsv_hist.len() != other.hsv_hist.len() || self.hsv_hist.is_empty() {
            return 0.0;
        }
        self.hsv_hist
            .iter()
            .zip(other.hsv_hist.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
            .clamp(0.0, 1.0)
    }
}

/// Complete offline AI culling analysis and burst ranking for one photo.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhotoCullingResult {
    pub status: CullingStatus,
    #[serde(default)]
    pub reasons: Vec<CullingReason>,
    /// Composite quality score in `0..=100`.
    pub overall_score: f32,
    /// Eye-ROI (or central subject fallback) focus sharpness score in `0..=100`.
    pub focus_score: f32,
    pub is_blurry: bool,
    pub eyes_closed: bool,
    /// Minimum evaluated EAR across prominent faces (`0.0` if no visible face eyes).
    pub min_ear: f32,
    pub face_count: u32,
    pub smile_score: f32,
    pub mouth_open: bool,
    pub exposure_score: f32,
    pub used_eye_focus: bool,
    #[serde(default)]
    pub faces: Vec<FaceCullingMetrics>,
    #[serde(default)]
    pub fingerprint: VisualFingerprint,
    #[serde(default)]
    pub capture_timestamp_ms: Option<i64>,
    #[serde(default)]
    pub group_id: Option<u32>,
    #[serde(default)]
    pub group_rank: Option<u32>,
    #[serde(default)]
    pub group_size: Option<u32>,
    #[serde(default)]
    pub is_group_best: bool,
}

struct Stage1Output {
    pts142: Vec<[f32; 2]>,
    vis142: Vec<f32>,
    pose_euler: [f32; 3],
}

/// Reusable CPU-only AI culling analyzer holding SCRFD + Stage-1 142-point facial landmark sessions.
pub struct CullingAnalyzer {
    scrfd: Scrfd,
    stage142: Session,
    config: CullingConfig,
}

impl CullingAnalyzer {
    /// Load SCRFD and `pm_landmark_142` ONNX models from `models_dir` strictly on CPU (0 GPU VRAM).
    pub fn new(models_dir: &Path, config: CullingConfig) -> Result<Self> {
        let scrfd_path = model_paths::resolve_model_file(models_dir, "scrfd");
        let scrfd_str = scrfd_path
            .to_str()
            .context("invalid SCRFD model path UTF-8")?;
        let scrfd = Scrfd::new_cpu(scrfd_str)
            .with_context(|| format!("load SCRFD CPU session from {}", scrfd_path.display()))?;

        let lm142_path = model_paths::resolve_model_file(models_dir, "pm_landmark_142");
        let lm142_str = lm142_path
            .to_str()
            .context("invalid pm_landmark_142 path UTF-8")?;
        let stage142 = pm_session_cpu(lm142_str).with_context(|| {
            format!(
                "load pm_landmark_142 CPU session from {}",
                lm142_path.display()
            )
        })?;

        Ok(Self {
            scrfd,
            stage142,
            config,
        })
    }

    pub fn config(&self) -> &CullingConfig {
        &self.config
    }

    /// Analyze a single oriented sRGB image (recommended max edge `1024..=1280`).
    pub fn analyze_rgb(
        &mut self,
        img: &image::RgbImage,
        capture_timestamp_ms: Option<i64>,
    ) -> Result<PhotoCullingResult> {
        self.analyze_rgb_with_af_box(img, capture_timestamp_ms, None)
    }

    /// Analyze a single oriented sRGB image with an optional normalized camera AF box
    /// (center `[0..1, 0..1]`, size `[0..1, 0..1]`) used when no prominent face eyes are present.
    pub fn analyze_rgb_with_af_box(
        &mut self,
        img: &image::RgbImage,
        capture_timestamp_ms: Option<i64>,
        af_box: Option<FocusPointBox>,
    ) -> Result<PhotoCullingResult> {
        let (w, h) = img.dimensions();
        anyhow::ensure!(w >= 8 && h >= 8, "image too small for culling ({w}x{h})");

        let gray = rgb_to_luma(img);
        let fingerprint = compute_visual_fingerprint(img, &gray);
        let detected = self.scrfd.detect(img)?;
        let face_count = detected.len() as u32;
        let prominent = select_prominent_faces(
            &detected,
            self.config.max_faces_per_photo,
            self.config.prominent_face_area_ratio,
        );

        let mut face_metrics = Vec::with_capacity(prominent.len());
        for face in prominent {
            if let Ok(metrics) = self.evaluate_face(img, &gray, face) {
                face_metrics.push(metrics);
            }
        }

        let (focus_score, used_eye_focus) = if let Some(eye_score) = aggregate_eye_focus(&face_metrics)
        {
            (eye_score, true)
        } else if let Some(af_score) =
            af_box.and_then(|box_area| compute_af_box_focus(&gray, w as usize, h as usize, box_area))
        {
            (af_score, false)
        } else {
            (compute_central_subject_focus(&gray, w as usize, h as usize), false)
        };

        let exposure_score = if !face_metrics.is_empty() {
            let sum: f32 = face_metrics.iter().map(|f| f.face_exposure_score).sum();
            sum / face_metrics.len() as f32
        } else {
            compute_region_exposure(&gray, w as usize, h as usize, 0, 0, w as usize, h as usize)
        };

        let eyes_closed = face_metrics.iter().any(|f| f.eyes_closed);
        let min_ear = face_metrics
            .iter()
            .filter(|f| f.min_ear > 0.0)
            .map(|f| f.min_ear)
            .fold(f32::INFINITY, f32::min);
        let min_ear = if min_ear.is_finite() { min_ear } else { 0.0 };

        let smile_score = face_metrics
            .iter()
            .map(|f| f.smile_score)
            .fold(0.0f32, f32::max);
        let mouth_open = face_metrics.iter().any(|f| f.mouth_open_ratio >= 0.22);
        let is_blurry = focus_score < self.config.blur_focus_threshold;

        let overall_score = compute_overall_score(
            focus_score,
            exposure_score,
            eyes_closed,
            is_blurry,
            min_ear,
            smile_score,
            !face_metrics.is_empty(),
        );

        let mut reasons = Vec::new();
        if eyes_closed {
            reasons.push(CullingReason::ClosedEye);
        }
        if is_blurry {
            reasons.push(CullingReason::Blurry);
        }

        let status = classify_single_status(
            overall_score,
            exposure_score,
            eyes_closed,
            is_blurry,
            self.config.pick_score_threshold,
        );
        let is_group_best = status == CullingStatus::Pick;

        Ok(PhotoCullingResult {
            status,
            reasons,
            overall_score,
            focus_score,
            is_blurry,
            eyes_closed,
            min_ear,
            face_count,
            smile_score,
            mouth_open,
            exposure_score,
            used_eye_focus,
            faces: face_metrics,
            fingerprint,
            capture_timestamp_ms,
            group_id: None,
            group_rank: None,
            group_size: None,
            is_group_best,
        })
    }

    fn evaluate_face(
        &mut self,
        img: &image::RgbImage,
        gray: &[f32],
        face: &Face,
    ) -> Result<FaceCullingMetrics> {
        let w = img.width() as f32;
        let h = img.height() as f32;
        let bbox = face.bbox;
        let bbox_norm = [
            (bbox[0] / w).clamp(0.0, 1.0),
            (bbox[1] / h).clamp(0.0, 1.0),
            (bbox[2] / w).clamp(0.0, 1.0),
            (bbox[3] / h).clamp(0.0, 1.0),
        ];

        let face_exposure_score = compute_region_exposure(
            gray,
            img.width() as usize,
            img.height() as usize,
            bbox[0].max(0.0) as usize,
            bbox[1].max(0.0) as usize,
            (bbox[2].ceil() as usize).min(img.width() as usize),
            (bbox[3].ceil() as usize).min(img.height() as usize),
        );

        let out = infer_stage1_142(&mut self.stage142, img, &bbox)?;
        let left_ear = compute_eye_ear_lm142(&out.pts142, lm194::LEFT_EYE.start);
        let right_ear = compute_eye_ear_lm142(&out.pts142, lm194::RIGHT_EYE.start);
        let left_vis = mean_slice(&out.vis142[lm194::LEFT_EYE]);
        let right_vis = mean_slice(&out.vis142[lm194::RIGHT_EYE]);
        let yaw = out.pose_euler[1];

        let (eyes_closed, min_ear) = evaluate_eye_closure(
            left_ear,
            right_ear,
            left_vis,
            right_vis,
            yaw,
            &self.config,
        );

        let left_roi = eye_roi_from_points(&out.pts142[lm194::LEFT_EYE]);
        let right_roi = eye_roi_from_points(&out.pts142[lm194::RIGHT_EYE]);
        let left_focus = if left_vis >= self.config.min_eye_visibility {
            compute_eye_roi_focus(gray, img.width() as usize, img.height() as usize, left_roi)
        } else {
            0.0
        };
        let right_focus = if right_vis >= self.config.min_eye_visibility {
            compute_eye_roi_focus(gray, img.width() as usize, img.height() as usize, right_roi)
        } else {
            0.0
        };
        let eye_focus_score = combine_pair_focus(left_focus, right_focus, left_vis, right_vis);

        let (smile_score, mouth_open_ratio) = compute_mouth_cues_lm142(&out.pts142);

        Ok(FaceCullingMetrics {
            bbox_norm,
            confidence: face.score,
            left_ear,
            right_ear,
            min_ear,
            left_eye_vis: left_vis,
            right_eye_vis: right_vis,
            eyes_closed,
            eye_focus_score,
            smile_score,
            mouth_open_ratio,
            pose_euler: Some(out.pose_euler),
            face_exposure_score,
        })
    }
}

/// Cluster visually & temporally proximate burst frames into groups (`group_id = 1..K`),
/// rank each group by composite quality (eyes open >> eye sharpness >> exposure/expression),
/// mark rank 1 as `is_group_best = true`, and flag suboptimal burst siblings.
pub fn cluster_and_rank_bursts(results: &mut [PhotoCullingResult], config: &CullingConfig) {
    let n = results.len();
    if n == 0 {
        return;
    }

    // Reset any previous burst assignments so re-clustering is idempotent.
    for item in results.iter_mut() {
        item.group_id = None;
        item.group_rank = None;
        item.group_size = None;
        item.reasons
            .retain(|r| *r != CullingReason::DuplicateSuboptimal);
        item.status = classify_single_status(
            item.overall_score,
            item.exposure_score,
            item.eyes_closed,
            item.is_blurry,
            config.pick_score_threshold,
        );
        item.is_group_best = item.status == CullingStatus::Pick;
    }

    if n < 2 {
        return;
    }

    // Sort indices chronologically (photos with EXIF timestamp first, then index order).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        match (
            results[a].capture_timestamp_ms,
            results[b].capture_timestamp_ms,
        ) {
            (Some(ta), Some(tb)) => ta.cmp(&tb).then_with(|| a.cmp(&b)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.cmp(&b),
        }
    });

    // Anchor-gated clustering prevents transitive drift across unrelated frames while
    // matching out-of-order burst siblings within a sliding candidate set.
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for &idx in &order {
        let mut best_cluster: Option<(usize, f32)> = None;
        for (cid, members) in clusters.iter().enumerate() {
            let anchor = members[0];
            let last = *members.last().unwrap();
            if let Some(sim) = burst_pair_similarity(&results[anchor], &results[idx], config) {
                let last_ok = anchor == last
                    || burst_pair_similarity(&results[last], &results[idx], config).is_some();
                if last_ok && best_cluster.is_none_or(|(_, prev)| sim > prev) {
                    best_cluster = Some((cid, sim));
                }
            }
        }
        if let Some((cid, _)) = best_cluster {
            clusters[cid].push(idx);
        } else {
            clusters.push(vec![idx]);
        }
    }

    let mut next_group_id = 1u32;
    for mut members in clusters {
        if members.len() < 2 {
            continue;
        }
        let gid = next_group_id;
        next_group_id += 1;
        let gsize = members.len() as u32;

        // Prefer recoverable exposures among equally sharp, open-eyed takes.
        members.sort_by(|&a, &b| {
            let ra = &results[a];
            let rb = &results[b];
            ra.eyes_closed
                .cmp(&rb.eyes_closed)
                .then_with(|| ra.is_blurry.cmp(&rb.is_blurry))
                .then_with(|| {
                    (ra.exposure_score <= EXPOSURE_FLOOR)
                        .cmp(&(rb.exposure_score <= EXPOSURE_FLOOR))
                })
                .then_with(|| rb.overall_score.total_cmp(&ra.overall_score))
                .then_with(|| rb.focus_score.total_cmp(&ra.focus_score))
                .then_with(|| a.cmp(&b))
        });

        for (rank0, &idx) in members.iter().enumerate() {
            let rank = (rank0 + 1) as u32;
            let item = &mut results[idx];
            item.group_id = Some(gid);
            item.group_rank = Some(rank);
            item.group_size = Some(gsize);
            if rank == 1 {
                item.is_group_best = !item.eyes_closed && !item.is_blurry
                    && item.exposure_score > EXPOSURE_FLOOR;
                if item.is_group_best {
                    item.status = CullingStatus::Pick;
                }
            } else {
                item.is_group_best = false;
                if !item.reasons.contains(&CullingReason::DuplicateSuboptimal) {
                    item.reasons.push(CullingReason::DuplicateSuboptimal);
                }
                if item.status == CullingStatus::Pick {
                    item.status = CullingStatus::Normal;
                }
            }
        }
    }
}

fn burst_pair_similarity(
    a: &PhotoCullingResult,
    b: &PhotoCullingResult,
    config: &CullingConfig,
) -> Option<f32> {
    let time_gap_secs = match (a.capture_timestamp_ms, b.capture_timestamp_ms) {
        (Some(ta), Some(tb)) => Some((ta - tb).unsigned_abs() as f64 / 1000.0),
        _ => None,
    };

    let cos = a.fingerprint.hsv_cosine(&b.fingerprint);
    let dh = a.fingerprint.dhash_distance(&b.fingerprint);
    let ah = a.fingerprint.ahash_distance(&b.fingerprint);
    let min_hamming = dh.min(ah);
    let avg_hamming = (dh + ah) / 2;

    match time_gap_secs {
        Some(dt) if dt <= config.burst_max_time_gap_secs => {
            let color_and_hash = cos >= config.burst_min_color_cosine
                && min_hamming <= config.burst_max_hash_hamming;
            // Exposure-bracketed or flickering-LED burst frames share near-identical structure
            // (exposure-invariant dHash & aHash) even when brightness shifts +/- 1.5 EV.
            let structural_burst = dh <= 8 && ah <= 8 && cos >= 0.65;
            if color_and_hash || structural_burst {
                Some(cos - (avg_hamming as f32) * 0.005)
            } else {
                None
            }
        }
        Some(dt) if dt <= config.burst_max_time_gap_secs * 4.0 => {
            // Slightly wider time window requires tighter visual match (near-identical framing).
            if (cos >= (config.burst_min_color_cosine + 0.06).min(0.96)
                && min_hamming <= config.burst_max_hash_hamming.min(12))
                || (dh <= 6 && ah <= 6 && cos >= 0.72)
            {
                Some(cos - (avg_hamming as f32) * 0.006)
            } else {
                None
            }
        }
        Some(_) => None,
        None => {
            // No EXIF timestamps: rely strictly on tight visual similarity.
            let tight_cos = (config.burst_min_color_cosine + 0.03).min(0.94);
            let tight_hamming = config.burst_max_hash_hamming.min(14);
            if (cos >= tight_cos && min_hamming <= tight_hamming && avg_hamming <= tight_hamming + 4)
                || (dh <= 5 && ah <= 5 && cos >= 0.72)
            {
                Some(cos - (avg_hamming as f32) * 0.005)
            } else {
                None
            }
        }
    }
}

fn select_prominent_faces(
    faces: &[Face],
    max_faces: usize,
    area_ratio: f32,
) -> Vec<&Face> {
    if faces.is_empty() || max_faces == 0 {
        return Vec::new();
    }
    let face_area = |f: &Face| {
        (f.bbox[2] - f.bbox[0]).max(0.0) * (f.bbox[3] - f.bbox[1]).max(0.0)
    };
    let mut ranked: Vec<&Face> = faces
        .iter()
        .filter(|f| {
            let bw = (f.bbox[2] - f.bbox[0]).max(0.0);
            let bh = (f.bbox[3] - f.bbox[1]).max(0.0);
            bw >= 24.0 && bh >= 24.0 && f.score >= 0.45
        })
        .collect();
    ranked.sort_by(|a, b| face_area(b).total_cmp(&face_area(a)));
    let Some(largest) = ranked.first().copied() else {
        return Vec::new();
    };
    let min_area = face_area(largest) * area_ratio.clamp(0.05, 1.0);
    ranked
        .into_iter()
        .filter(|f| face_area(f) >= min_area)
        .take(max_faces)
        .collect()
}

fn infer_stage1_142(
    session: &mut Session,
    img: &image::RgbImage,
    bbox: &[f32; 4],
) -> Result<Stage1Output> {
    anyhow::ensure!(
        img.width() > 0
            && img.height() > 0
            && bbox.iter().all(|v| v.is_finite())
            && bbox[2] > bbox[0]
            && bbox[3] > bbox[1],
        "invalid landmark142 image or face box"
    );
    let bw = bbox[2] - bbox[0];
    let bh = bbox[3] - bbox[1];
    let cx = (bbox[0] + bbox[2]) * 0.5;
    let cy = (bbox[1] + bbox[3]) * 0.5;
    let base_side = (bw.max(bh) * STAGE1_BBOX_SCALE).max(STAGE1_MIN_BASE_SIDE);
    let scale = STAGE1_SIZE as f32 / base_side;
    let tx = STAGE1_SIZE as f32 * 0.5 - cx * scale;
    let ty = STAGE1_SIZE as f32 * 0.5 - cy * scale;
    let inv_scale = 1.0 / scale;

    let input = sample_bilinear_imagenet(img, STAGE1_SIZE, inv_scale, tx, ty);
    let val = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let (coords142, vis_raw, pose_raw) = SessionRunExt::run_shrunk(
        session,
        ort::inputs![val],
        |e| anyhow::anyhow!("culling landmark142 run: {e:?}"),
        |outputs| {
            let coords142 = extract_tensor(outputs, "landmarks_142", 0)?;
            anyhow::ensure!(
                coords142.len() == lm194::FLAT_142 && coords142.iter().all(|v| v.is_finite()),
                "unexpected landmarks_142 len {}",
                coords142.len()
            );
            let vis_raw = extract_tensor(outputs, "visibility_142", 1)?;
            anyhow::ensure!(
                vis_raw.len() == lm194::BASE_142 && vis_raw.iter().all(|v| v.is_finite()),
                "unexpected visibility_142 len {}",
                vis_raw.len()
            );
            let pose_raw = extract_tensor(outputs, "pose_euler", 2)?;
            anyhow::ensure!(
                pose_raw.len() == lm194::POSE_EULER_LEN && pose_raw.iter().all(|v| v.is_finite()),
                "unexpected pose_euler len {}",
                pose_raw.len()
            );
            Ok((coords142, vis_raw, pose_raw))
        },
    )?;

    let mut pts142 = Vec::with_capacity(lm194::BASE_142);
    for i in 0..lm194::BASE_142 {
        let lx = coords142[i * 2] * STAGE1_SIZE as f32;
        let ly = coords142[i * 2 + 1] * STAGE1_SIZE as f32;
        pts142.push([(lx - tx) * inv_scale, (ly - ty) * inv_scale]);
    }
    let vis142 = vis_raw.into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let pose_euler = [
        pose_raw[0].clamp(-POSE_EULER_CLAMP_DEG, POSE_EULER_CLAMP_DEG),
        pose_raw[1].clamp(-POSE_EULER_CLAMP_DEG, POSE_EULER_CLAMP_DEG),
        pose_raw[2].clamp(-POSE_EULER_CLAMP_DEG, POSE_EULER_CLAMP_DEG),
    ];

    Ok(Stage1Output {
        pts142,
        vis142,
        pose_euler,
    })
}

fn extract_tensor(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    fallback_idx: usize,
) -> Result<Vec<f32>> {
    if let Some(val) = outputs.get(name) {
        let (_, data) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        return Ok(data.to_vec());
    }
    let (_, val) = outputs
        .iter()
        .nth(fallback_idx)
        .with_context(|| format!("missing output {name} (#{fallback_idx})"))?;
    let (_, data) = val
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(data.to_vec())
}

fn sample_bilinear_imagenet(
    img: &image::RgbImage,
    side: u32,
    inv_scale: f32,
    tx: f32,
    ty: f32,
) -> Array4<f32> {
    let mut input = Array4::<f32>::zeros((1, 3, side as usize, side as usize));
    let w = img.width() as i32;
    let h = img.height() as i32;
    let raw = img.as_raw();
    let stride = img.width() as usize * 3;
    let sample_ch = |xx: i32, yy: i32, c: usize| -> f32 {
        if xx < 0 || yy < 0 || xx >= w || yy >= h {
            0.0
        } else {
            raw[yy as usize * stride + xx as usize * 3 + c] as f32
        }
    };
    for y in 0..side {
        let sy = (y as f32 - ty) * inv_scale;
        let fy = sy.floor();
        let iy = fy as i32;
        let wy = sy - fy;
        for x in 0..side {
            let sx = (x as f32 - tx) * inv_scale;
            let fx = sx.floor();
            let ix = fx as i32;
            let wx = sx - fx;
            for c in 0..3 {
                let top = sample_ch(ix, iy, c) * (1.0 - wx) + sample_ch(ix + 1, iy, c) * wx;
                let bot = sample_ch(ix, iy + 1, c) * (1.0 - wx) + sample_ch(ix + 1, iy + 1, c) * wx;
                let rgb = top * (1.0 - wy) + bot * wy;
                input[[0, c, y as usize, x as usize]] =
                    (rgb / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }
    input
}

/// Roll-normalized Eye Aspect Ratio on `lm194` 8-point eyelid contours:
/// `0 = outer corner, 1..3 = upper lid (outer->inner), 4 = inner corner, 5..7 = lower lid (inner->outer)`.
fn compute_eye_ear_lm142(pts: &[[f32; 2]], start: usize) -> f32 {
    let p = &pts[start..start + 8];
    let cx = p[4][0] - p[0][0];
    let cy = p[4][1] - p[0][1];
    let width = cx.hypot(cy);
    if width < 1e-3 {
        return 0.0;
    }
    // Unit perpendicular to the eye corner axis removes head roll completely.
    let ux = -cy / width;
    let uy = cx / width;
    let perp = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]) * ux + (a[1] - b[1]) * uy).abs();
    let d1 = perp(p[1], p[7]);
    let d2 = perp(p[2], p[6]);
    let d3 = perp(p[3], p[5]);
    (0.25 * d1 + 0.50 * d2 + 0.25 * d3) / width
}

fn evaluate_eye_closure(
    left_ear: f32,
    right_ear: f32,
    left_vis: f32,
    right_vis: f32,
    yaw_deg: f32,
    config: &CullingConfig,
) -> (bool, f32) {
    if yaw_deg.abs() > config.max_eye_yaw_deg {
        return (false, 0.0);
    }
    // Under strong 3/4 yaw (>22 deg), the far eye is foreshortened; require stronger visibility
    // on the far side while still evaluating the camera-facing eye reliably.
    let left_ok = left_vis >= config.min_eye_visibility && (yaw_deg >= -24.0 || left_vis >= 0.72);
    let right_ok = right_vis >= config.min_eye_visibility && (yaw_deg <= 24.0 || right_vis >= 0.72);

    match (left_ok, right_ok) {
        (true, true) => {
            let min_ear = left_ear.min(right_ear);
            let max_ear = left_ear.max(right_ear);
            let mean_ear = 0.5 * (left_ear + right_ear);
            let closed = min_ear < config.ear_single_eye_threshold
                || (mean_ear < config.ear_both_eyes_threshold && max_ear < 0.215);
            (closed, min_ear)
        }
        (true, false) => (left_ear < config.ear_single_eye_threshold, left_ear),
        (false, true) => (right_ear < config.ear_single_eye_threshold, right_ear),
        (false, false) => (false, 0.0),
    }
}

fn compute_mouth_cues_lm142(pts: &[[f32; 2]]) -> (f32, f32) {
    let left_c = pts[lm194::MOUTH_LEFT_CORNER];
    let right_c = pts[lm194::MOUTH_RIGHT_CORNER];
    let inner_up = pts[lm194::MOUTH_INNER_UPPER_CENTER];
    let inner_lo = pts[lm194::MOUTH_INNER_LOWER_CENTER];
    let outer_up = pts[lm194::MOUTH_UPPER_CENTER];
    let outer_lo = pts[lm194::MOUTH_LOWER_CENTER];

    let mouth_w = dist2(left_c, right_c).max(1.0);
    let inner_h = dist2(inner_up, inner_lo);
    let mouth_open_ratio = (inner_h / mouth_w).clamp(0.0, 1.5);

    // Smile cue: mouth width normalized by inter-ocular distance + upturned corners relative to mouth center.
    let iod = dist2(pts[lm194::LEFT_EYE_ANCHOR], pts[lm194::RIGHT_EYE_ANCHOR]).max(1.0);
    let width_ratio = (mouth_w / iod - 0.62) / 0.34;

    let ex = pts[lm194::RIGHT_EYE_ANCHOR][0] - pts[lm194::LEFT_EYE_ANCHOR][0];
    let ey = pts[lm194::RIGHT_EYE_ANCHOR][1] - pts[lm194::LEFT_EYE_ANCHOR][1];
    let elen = ex.hypot(ey).max(1e-3);
    // Downward facial vertical axis (pointing eyes -> chin).
    let down_x = -ey / elen;
    let down_y = ex / elen;
    let mid_lip = [
        0.5 * (outer_up[0] + outer_lo[0]),
        0.5 * (outer_up[1] + outer_lo[1]),
    ];
    let corner_mid = [
        0.5 * (left_c[0] + right_c[0]),
        0.5 * (left_c[1] + right_c[1]),
    ];
    // Positive when corners are lifted above the vertical lip center (smiling curve).
    let corner_lift =
        ((mid_lip[0] - corner_mid[0]) * down_x + (mid_lip[1] - corner_mid[1]) * down_y) / mouth_w;
    let lift_term = ((corner_lift + 0.02) / 0.14).clamp(0.0, 1.0);
    let open_smile = (mouth_open_ratio / 0.25).clamp(0.0, 1.0);
    let smile_score = (0.45 * width_ratio.clamp(0.0, 1.0) + 0.40 * lift_term + 0.15 * open_smile)
        .clamp(0.0, 1.0);

    (smile_score, mouth_open_ratio)
}

#[derive(Clone, Copy)]
struct EyeRoi {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    eye_width: f32,
}

fn eye_roi_from_points(pts: &[[f32; 2]]) -> EyeRoi {
    let mut x1 = f32::INFINITY;
    let mut y1 = f32::INFINITY;
    let mut x2 = f32::NEG_INFINITY;
    let mut y2 = f32::NEG_INFINITY;
    for &[x, y] in pts {
        x1 = x1.min(x);
        y1 = y1.min(y);
        x2 = x2.max(x);
        y2 = y2.max(y);
    }
    let ew = (x2 - x1).max(y2 - y1).max(4.0);
    EyeRoi {
        x1: x1 - ew * 0.30,
        y1: y1 - ew * 0.42,
        x2: x2 + ew * 0.30,
        y2: y2 + ew * 0.42,
        eye_width: ew,
    }
}

/// Compute scale- and contrast-normalized Eye-ROI focus score (`0..=100`).
///
/// Combines:
/// - `hf_ratio = lap_p90 / (ten_p85 + 2.0)`: high-frequency edge steepness ratio that stays
///   invariant across macro close-ups (`eye_width ~ 115 px`) and full-body portraits (`15 px`),
///   dropping sharply from `~0.80–1.20` (tack sharp) down to `<= 0.22` (defocused / blurred).
/// - `edge_strength`: guards against flat low-contrast or pure sensor-noise patches.
fn compute_eye_roi_focus(gray: &[f32], img_w: usize, img_h: usize, roi: EyeRoi) -> f32 {
    let ix1 = (roi.x1.floor().max(0.0) as usize).min(img_w);
    let iy1 = (roi.y1.floor().max(0.0) as usize).min(img_h);
    let ix2 = (roi.x2.ceil().max(0.0) as usize).min(img_w);
    let iy2 = (roi.y2.ceil().max(0.0) as usize).min(img_h);
    let rw = ix2.saturating_sub(ix1);
    let rh = iy2.saturating_sub(iy1);
    if rw < 6 || rh < 6 {
        return 0.0;
    }

    let mut patch = Vec::with_capacity(rw * rh);
    for y in iy1..iy2 {
        let row = &gray[y * img_w + ix1..y * img_w + ix2];
        patch.extend_from_slice(row);
    }

    let native_score = focus_score_from_patch(&patch, rw, rh);
    // For tight macro close-ups (large eye ROI), also evaluate a 2x downsampled pyramid level
    // so fine eyelashes spanning several pixels still register full optical crispness while
    // genuinely defocused eyes stay blurred at both scales.
    if roi.eye_width > 56.0 && rw >= 16 && rh >= 16 {
        let (dw, dh, down) = downsample_2x(&patch, rw, rh);
        let down_score = focus_score_from_patch(&down, dw, dh);
        native_score.max(down_score)
    } else {
        native_score
    }
}

fn downsample_2x(patch: &[f32], w: usize, h: usize) -> (usize, usize, Vec<f32>) {
    let dw = w / 2;
    let dh = h / 2;
    let mut out = Vec::with_capacity(dw * dh);
    for y in 0..dh {
        let r0 = (y * 2) * w;
        let r1 = (y * 2 + 1) * w;
        for x in 0..dw {
            let x2 = x * 2;
            let avg =
                0.25 * (patch[r0 + x2] + patch[r0 + x2 + 1] + patch[r1 + x2] + patch[r1 + x2 + 1]);
            out.push(avg);
        }
    }
    (dw, dh, out)
}

fn focus_score_from_patch(patch: &[f32], w: usize, h: usize) -> f32 {
    if w < 4 || h < 4 {
        return 0.0;
    }
    let inner = (w - 2) * (h - 2);
    let mut ten = Vec::with_capacity(inner);
    let mut lap = Vec::with_capacity(inner);

    for y in 1..h - 1 {
        let rm1 = (y - 1) * w;
        let r0 = y * w;
        let rp1 = (y + 1) * w;
        for x in 1..w - 1 {
            let tl = patch[rm1 + x - 1];
            let tc = patch[rm1 + x];
            let tr = patch[rm1 + x + 1];
            let ml = patch[r0 + x - 1];
            let mc = patch[r0 + x];
            let mr = patch[r0 + x + 1];
            let bl = patch[rp1 + x - 1];
            let bc = patch[rp1 + x];
            let br = patch[rp1 + x + 1];

            let gx = 0.5 * (mr - ml) + 0.25 * ((tr - tl) + (br - bl));
            let gy = 0.5 * (bc - tc) + 0.25 * ((bl - tl) + (br - tr));
            ten.push(gx.hypot(gy));
            lap.push((tc + bc + ml + mr - 4.0 * mc).abs());
        }
    }

    let ten_p85 = percentile(&mut ten, 0.85);
    let lap_p90 = percentile(&mut lap, 0.90);
    if ten_p85 < 1.5 && lap_p90 < 1.5 {
        return 0.0;
    }

    // High-frequency crispness ratio: tack-sharp ~0.75..1.35, soft ~0.40..0.60, blurry <=0.25.
    let hf_ratio = lap_p90 / (ten_p85 + 2.0);
    let ratio_norm = ((hf_ratio - 0.14) / 0.72).clamp(0.0, 1.15);

    // Absolute gradient energy (log-compressed) guards against flat low-contrast noise patches.
    let lap_norm = ((lap_p90 + 1.0).ln() / 32.0_f32.ln()).clamp(0.0, 1.15);
    let ten_norm = ((ten_p85 + 1.0).ln() / 36.0_f32.ln()).clamp(0.0, 1.10);
    let energy = 0.65 * lap_norm + 0.35 * ten_norm;

    // Multiplicative blend ensures BOTH sharp high-frequency edge profile AND real edge energy.
    let raw = (0.68 * ratio_norm + 0.32 * energy) * (0.35 + 0.65 * energy.min(1.0));
    (raw * 96.0).clamp(0.0, 100.0)
}

fn combine_pair_focus(left: f32, right: f32, left_vis: f32, right_vis: f32) -> f32 {
    let l_ok = left_vis >= 0.45 && left > 0.0;
    let r_ok = right_vis >= 0.45 && right > 0.0;
    match (l_ok, r_ok) {
        // In shallow-DOF 3/4 portraits, the near eye is critically focused while the far eye
        // naturally falls slightly out of the focal plane; weight the sharper eye predominantly.
        (true, true) => 0.75 * left.max(right) + 0.25 * left.min(right),
        (true, false) => left,
        (false, true) => right,
        (false, false) => 0.0,
    }
}

fn aggregate_eye_focus(faces: &[FaceCullingMetrics]) -> Option<f32> {
    let valid: Vec<f32> = faces
        .iter()
        .map(|f| f.eye_focus_score)
        .filter(|&s| s > 0.0)
        .collect();
    if valid.is_empty() {
        return None;
    }
    // Primary (largest) face anchors focus score; secondary prominent faces blend lightly.
    if valid.len() == 1 {
        Some(valid[0])
    } else {
        let primary = valid[0];
        let rest_avg = valid[1..].iter().sum::<f32>() / (valid.len() - 1) as f32;
        Some(0.75 * primary + 0.25 * rest_avg)
    }
}

/// Camera autofocus region in normalized upright coordinates `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug)]
pub struct FocusPointBox {
    pub center: [f32; 2],
    pub size: [f32; 2],
}

/// Evaluate sharpness around the camera-reported autofocus box for non-portrait shots.
fn compute_af_box_focus(
    gray: &[f32],
    w: usize,
    h: usize,
    af_box: FocusPointBox,
) -> Option<f32> {
    if !(0.0..=1.0).contains(&af_box.center[0])
        || !(0.0..=1.0).contains(&af_box.center[1])
        || w < 16
        || h < 16
    {
        return None;
    }
    let cx = af_box.center[0] * w as f32;
    let cy = af_box.center[1] * h as f32;
    let bw = (af_box.size[0] * w as f32).clamp(36.0, (w as f32) * 0.50);
    let bh = (af_box.size[1] * h as f32).clamp(36.0, (h as f32) * 0.50);
    let ix1 = ((cx - 0.5 * bw).floor().max(0.0) as usize).min(w.saturating_sub(1));
    let iy1 = ((cy - 0.5 * bh).floor().max(0.0) as usize).min(h.saturating_sub(1));
    let ix2 = ((cx + 0.5 * bw).ceil() as usize).clamp(ix1 + 1, w);
    let iy2 = ((cy + 0.5 * bh).ceil() as usize).clamp(iy1 + 1, h);
    let rw = ix2.saturating_sub(ix1);
    let rh = iy2.saturating_sub(iy1);
    if rw < 12 || rh < 12 {
        return None;
    }
    let mut patch = Vec::with_capacity(rw * rh);
    for y in iy1..iy2 {
        patch.extend_from_slice(&gray[y * w + ix1..y * w + ix2]);
    }
    Some(focus_score_from_patch(&patch, rw, rh))
}

/// Central subject sharpness fallback for non-portrait photos (pets, products, landscapes).
/// Samples a 3x3 grid inside the central 64% frame and averages the top 2 sharpest tiles so
/// shallow-DOF subjects with soft bokeh margins are never penalized.
fn compute_central_subject_focus(gray: &[f32], w: usize, h: usize) -> f32 {
    let x0 = (w as f32 * 0.18) as usize;
    let y0 = (h as f32 * 0.18) as usize;
    let cw = (w as f32 * 0.64) as usize;
    let ch = (h as f32 * 0.64) as usize;
    let tw = (cw / 3).max(8);
    let th = (ch / 3).max(8);

    let mut tile_scores = Vec::with_capacity(9);
    for gy in 0..3 {
        for gx in 0..3 {
            let ix1 = (x0 + gx * tw).min(w);
            let iy1 = (y0 + gy * th).min(h);
            let ix2 = (ix1 + tw).min(w);
            let iy2 = (iy1 + th).min(h);
            let rw = ix2.saturating_sub(ix1);
            let rh = iy2.saturating_sub(iy1);
            if rw < 8 || rh < 8 {
                continue;
            }
            let mut patch = Vec::with_capacity(rw * rh);
            for y in iy1..iy2 {
                patch.extend_from_slice(&gray[y * w + ix1..y * w + ix2]);
            }
            tile_scores.push(focus_score_from_patch(&patch, rw, rh));
        }
    }
    if tile_scores.is_empty() {
        return 0.0;
    }
    tile_scores.sort_by(|a, b| b.total_cmp(a));
    if tile_scores.len() >= 2 {
        0.65 * tile_scores[0] + 0.35 * tile_scores[1]
    } else {
        tile_scores[0]
    }
}

const EXPOSURE_FLOOR: f32 = 15.0;

fn compute_region_exposure(
    gray: &[f32],
    w: usize,
    h: usize,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
) -> f32 {
    let x1 = x1.min(w);
    let y1 = y1.min(h);
    let x2 = x2.min(w);
    let y2 = y2.min(h);
    if x2 <= x1 || y2 <= y1 {
        return 75.0;
    }
    let step = (((x2 - x1) * (y2 - y1)) / 2048).max(1);
    let mut sum = 0.0f64;
    let mut clipped_hi = 0usize;
    let mut crushed_lo = 0usize;
    let mut count = 0usize;

    let mut idx = 0usize;
    for y in y1..y2 {
        let row = &gray[y * w + x1..y * w + x2];
        for &v in row {
            if idx % step == 0 {
                sum += v as f64;
                if v >= 246.0 {
                    clipped_hi += 1;
                } else if v <= 12.0 {
                    crushed_lo += 1;
                }
                count += 1;
            }
            idx += 1;
        }
    }
    if count == 0 {
        return 75.0;
    }
    let mean = (sum / count as f64) as f32 / 255.0;
    let hi_frac = clipped_hi as f32 / count as f32;
    let lo_frac = crushed_lo as f32 / count as f32;

    // Ideal face/subject mean luminance sits broadly in 0.28..0.78 (accommodates dark/fair skin
    // and moody/high-key portraits without harsh bias; penalizes severe clipping/underexposure).
    let mean_penalty = if mean < 0.22 {
        ((0.22 - mean) / 0.22) * 45.0
    } else if mean > 0.84 {
        ((mean - 0.84) / 0.16) * 45.0
    } else {
        0.0
    };
    let clip_penalty = (hi_frac - 0.08).max(0.0) * 90.0 + (lo_frac - 0.18).max(0.0) * 60.0;
    (96.0 - mean_penalty - clip_penalty).clamp(EXPOSURE_FLOOR, 100.0)
}

fn compute_overall_score(
    focus_score: f32,
    exposure_score: f32,
    eyes_closed: bool,
    is_blurry: bool,
    min_ear: f32,
    smile_score: f32,
    has_face: bool,
) -> f32 {
    let eye_openness_score = if !has_face {
        80.0
    } else if eyes_closed {
        15.0
    } else if min_ear > 0.0 {
        ((min_ear - 0.14) / 0.18).clamp(0.0, 1.0) * 85.0 + 15.0 * smile_score
    } else {
        75.0 + 15.0 * smile_score
    };

    let mut score = 0.62 * focus_score + 0.20 * exposure_score + 0.18 * eye_openness_score;
    if eyes_closed {
        score -= 35.0;
    }
    if is_blurry {
        score -= 30.0;
    }
    score.clamp(0.0, 100.0)
}

fn classify_single_status(
    overall_score: f32,
    exposure_score: f32,
    eyes_closed: bool,
    is_blurry: bool,
    pick_threshold: f32,
) -> CullingStatus {
    if eyes_closed || is_blurry {
        CullingStatus::Reject
    } else if exposure_score <= EXPOSURE_FLOOR {
        // Sharp high-contrast edges can survive even when the subject is
        // completely clipped. Keep it available for review without auto-picking.
        CullingStatus::Review
    } else if overall_score >= pick_threshold {
        CullingStatus::Pick
    } else if overall_score >= 54.0 {
        CullingStatus::Normal
    } else {
        CullingStatus::Review
    }
}

fn compute_visual_fingerprint(img: &image::RgbImage, gray: &[f32]) -> VisualFingerprint {
    let w = img.width() as usize;
    let h = img.height() as usize;

    // 1. 9x8 area-averaged grayscale grid -> 64-bit dHash
    let mut g9x8 = [0.0f32; 9 * 8];
    for gy in 0..8 {
        let y0 = gy * h / 8;
        let y1 = ((gy + 1) * h / 8).max(y0 + 1).min(h);
        for gx in 0..9 {
            let x0 = gx * w / 9;
            let x1 = ((gx + 1) * w / 9).max(x0 + 1).min(w);
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += gray[y * w + x];
                    cnt += 1;
                }
            }
            g9x8[gy * 9 + gx] = sum / cnt.max(1) as f32;
        }
    }
    let mut dhash64 = 0u64;
    let mut bit = 0u32;
    for gy in 0..8 {
        for gx in 0..8 {
            if g9x8[gy * 9 + gx] > g9x8[gy * 9 + gx + 1] {
                dhash64 |= 1u64 << bit;
            }
            bit += 1;
        }
    }

    // 2. 8x8 area-averaged grayscale grid -> 64-bit aHash
    let mut g8x8 = [0.0f32; 64];
    let mut mean_sum = 0.0f32;
    for gy in 0..8 {
        let y0 = gy * h / 8;
        let y1 = ((gy + 1) * h / 8).max(y0 + 1).min(h);
        for gx in 0..8 {
            let x0 = gx * w / 8;
            let x1 = ((gx + 1) * w / 8).max(x0 + 1).min(w);
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += gray[y * w + x];
                    cnt += 1;
                }
            }
            let avg = sum / cnt.max(1) as f32;
            g8x8[gy * 8 + gx] = avg;
            mean_sum += avg;
        }
    }
    let mean = mean_sum / 64.0;
    let mut ahash64 = 0u64;
    for (i, &val) in g8x8.iter().enumerate() {
        if val >= mean {
            ahash64 |= 1u64 << i;
        }
    }

    // 3. 2x2-quadrant exposure-normalized spatial HSV histogram (96 dims, L2-normalized).
    let mut hist = vec![0.0f32; HSV_DESC_DIM];
    let raw = img.as_raw();
    let sample_n = 48usize;
    let mean_v_norm = (mean / 255.0).max(0.08);
    for sy in 0..sample_n {
        let y = (sy * h + h / 2) / sample_n;
        let qy = usize::from(sy >= sample_n / 2);
        for sx in 0..sample_n {
            let x = (sx * w + w / 2) / sample_n;
            let qx = usize::from(sx >= sample_n / 2);
            let qbase = (qy * 2 + qx) * HSV_QUAD_BINS;
            let idx = (y.min(h - 1) * w + x.min(w - 1)) * 3;
            let r = raw[idx] as f32 / 255.0;
            let g = raw[idx + 1] as f32 / 255.0;
            let b = raw[idx + 2] as f32 / 255.0;
            let (hue, sat, val) = rgb_to_hsv(r, g, b);
            // Relative luminance keeps exposure-bracketed bursts (+/- 1.5 EV) in matching V bins.
            let rel_val = (val / (2.0 * mean_v_norm)).clamp(0.0, 0.999_99);
            let hb = ((hue * HSV_H_BINS as f32) as usize).min(HSV_H_BINS - 1);
            let sb = ((sat * HSV_S_BINS as f32) as usize).min(HSV_S_BINS - 1);
            let vb = ((rel_val * HSV_V_BINS as f32) as usize).min(HSV_V_BINS - 1);
            // Weight hue vote by chroma so near-neutral backgrounds don't jitter hue bins.
            hist[qbase + hb] += 0.25 + 0.75 * sat;
            hist[qbase + HSV_H_BINS + sb] += 0.9;
            hist[qbase + HSV_H_BINS + HSV_S_BINS + vb] += 0.65;
        }
    }
    let norm = hist.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut hist {
            *v /= norm;
        }
    }

    VisualFingerprint {
        dhash64,
        ahash64,
        hsv_hist: hist,
    }
}

fn rgb_to_luma(img: &image::RgbImage) -> Vec<f32> {
    let raw = img.as_raw();
    let mut gray = Vec::with_capacity((img.width() * img.height()) as usize);
    for px in raw.chunks_exact(3) {
        gray.push(0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32);
    }
    gray
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let val = max;
    let sat = if max > 1e-6 { delta / max } else { 0.0 };
    let hue = if delta <= 1e-6 {
        0.0
    } else if (max - r).abs() <= 1e-6 {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if (max - g).abs() <= 1e-6 {
        (((b - r) / delta) + 2.0) / 6.0
    } else {
        (((r - g) / delta) + 4.0) / 6.0
    };
    (hue.clamp(0.0, 0.999_99), sat.clamp(0.0, 1.0), val.clamp(0.0, 1.0))
}

fn percentile(values: &mut [f32], q: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let k = ((values.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = values.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *nth
}

fn mean_slice(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f32>() / values.len() as f32
}

#[inline]
fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn af_box_focus_prefers_sharp_offcenter_subject_over_blurred_center() {
        let w = 256usize;
        let h = 256usize;
        let mut gray = vec![128.0f32; w * h];
        // Make top-left off-center corner region (x: 4..44, y: 4..44, outside central 64%) crisp.
        for y in 4..44 {
            for x in 4..44 {
                gray[y * w + x] = if (x + y) % 2 == 0 { 235.0 } else { 20.0 };
            }
        }
        let center_blur = compute_central_subject_focus(&gray, w, h);
        let af_sharp = compute_af_box_focus(
            &gray,
            w,
            h,
            FocusPointBox {
                center: [24.0 / 256.0, 24.0 / 256.0],
                size: [40.0 / 256.0, 40.0 / 256.0],
            },
        )
        .unwrap();
        assert!(
            af_sharp > center_blur + 50.0,
            "expected off-center AF box ({af_sharp:.2}) >> blurred center ({center_blur:.2})"
        );
    }
}
