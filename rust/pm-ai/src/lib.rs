//! PixelMaster AI analysis layer — CPU ONNX inference at import/select time.
//!
//! M2 models: SCRFD (face detect + 5 kps). All inference runs off the render
//! path on downscaled mips; editing itself does zero inference (AIContext).

use serde::{Deserialize, Serialize};

#[cfg(feature = "native-capi")]
pub mod native_capi;

pub mod ai_color_match;
pub mod analysis_cache;
pub mod analyzer;
pub mod analysis_models;
pub mod anatomy;
mod area_resize;
pub mod portrait_trace;
pub mod body_condition_inputs;
pub mod body_condition_v1;
pub mod body_parser;
pub mod body_shaping_local_v1;
pub mod body_shaping_local_v1_inputs;
pub mod body_shaping_materials;
pub mod body_shaping_scene;
pub mod body_shaping_v1;
pub mod body_shaping_v1_inputs;
pub mod clothes_wrinkle;
pub mod culling;
pub mod cw_v6;
pub mod depth;
pub mod eyelid_v2;
pub mod face_flow;
pub mod guided_filter;
pub mod hair_smooth;
pub mod jawline;
pub mod jw_v6;
pub mod inference_cancellation;
pub mod inpaint;
mod inpaint_seam_shield;
pub mod denoise;
pub mod landmark;
pub mod matting;
pub mod matting_refine;
pub mod model_manifest;
pub mod model_paths;
pub mod model_source;
pub mod parser;
pub mod passerby;
pub mod perf_trace;
pub mod person_detector;
pub mod person_role;
pub mod pose;
pub mod qyg_v21;
pub mod reconcile;
pub mod retouch;
pub mod sam2;
pub mod scene_seg;
pub mod scrfd;
pub mod session;
pub mod skin_db;
pub mod sxb_v2;
mod subject_ranking;
pub mod retouch_endpoint;
pub mod tensor_boundary;
#[cfg(feature = "wgpu-backend")]
pub mod owned_executor;
pub mod warp;
pub mod wrinkles_323;

/// One detected face, coordinates in source-image pixels.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Face {
    /// [x1, y1, x2, y2]
    pub bbox: [f32; 4],
    pub score: f32,
    /// 5 keypoints (left eye, right eye, nose, left mouth corner, right mouth corner)
    pub kps: [[f32; 2]; 5],
    /// 106-point compatibility landmarks projected from `landmarks_194`, same pixel space as bbox
    #[serde(default)]
    pub landmarks: Vec<[f32; 2]>,
    /// Native 142 + 52 points only. Geometry synthesized from 106 stays local to the warp.
    #[serde(default)]
    pub landmarks_194: Option<Vec<[f32; 2]>>,
    /// Stage-one scores in original point order. No scores exist for the 52 extension points.
    #[serde(default)]
    pub visibility_142: Option<Vec<f32>>,
    /// Optional 3D head pose Euler angles `(pitch, yaw, roll)` in degrees from Stage-1 142 landmarks.
    #[serde(default)]
    pub pose_euler: Option<[f32; 3]>,
    /// robust per-face reference skin color in display RGB (0..1)
    #[serde(default)]
    pub skin_tone: [f32; 3],
    /// derived eye/mouth regions (same pixel space)
    #[serde(default)]
    pub regions: Option<FaceRegions>,
    /// Runtime-only compatibility assignment from the current pose detector; never persistent.
    #[serde(default)]
    pub person_id: Option<u8>,
    /// Persistent entity identity assigned only by single-photo reconciliation.
    #[serde(default)]
    pub instance_id: Option<pm_domain::InstanceId>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FaceRegions {
    /// [cx, cy, r]
    pub eye_l: [f32; 3],
    pub eye_r: [f32; 3],
    /// [cx, cy, rx, ry]
    pub mouth: [f32; 4],
}

/// Per-photo analysis result (produced once, cached in the library entry).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct AIContext {
    pub faces: Vec<Face>,
    #[serde(default)]
    pub poses: Vec<pose::PoseInstance>,
    pub model: String,
    /// Content identity boundary. Reconciliation never crosses source keys.
    #[serde(default)]
    pub source_key: Option<String>,
    /// Geometry-independent observations retained even when model artifacts become stale.
    #[serde(default)]
    pub identity_ledger: Vec<reconcile::IdentityRecord>,
}

impl Face {
    pub(crate) fn valid_visibility_142(&self) -> bool {
        let Some(scores) = &self.visibility_142 else { return true };
        self.landmarks_194.as_ref().is_some_and(|pts| pts.len() == anatomy::lm194::TOTAL)
            && scores.len() == anatomy::lm194::BASE_142
            && scores.iter().all(|v| (0.0..=1.0).contains(v))
    }
}

/// Derived facial regions (uv-normalized at upload time by caller):
/// eye_l = [cx,cy,r], eye_r = [cx,cy,r], mouth = [cx,cy,rx,ry].
/// Prefers native `landmarks_194` (`pm_landmark_142`) and falls back to 106-point
/// compatibility landmarks only when `landmarks_194` is absent (e.g. synthetic fixtures).
pub fn derive_regions(face: &Face) -> Option<FaceRegions> {
    let stats = |pts: &[[f32; 2]]| -> ([f32; 2], f32) {
        if pts.is_empty() {
            return ([0.0, 0.0], 0.0);
        }
        let mut c = [0.0f32; 2];
        for p in pts {
            c[0] += p[0] / pts.len() as f32;
            c[1] += p[1] / pts.len() as f32;
        }
        let r = pts
            .iter()
            .map(|p| (p[0] - c[0]).hypot(p[1] - c[1]))
            .fold(0.0f32, f32::max);
        (c, r)
    };
    let (elc, elr, erc, err, moc, mor) = if let Some(pts) = face
        .landmarks_194
        .as_deref()
        .filter(|p| p.len() >= anatomy::lm194::BASE_142 && p[..anatomy::lm194::BASE_142].iter().flatten().all(|v| v.is_finite()))
    {
        let (elc, elr) = stats(&pts[anatomy::lm194::LEFT_EYE]);
        let (erc, err) = stats(&pts[anatomy::lm194::RIGHT_EYE]);
        let (moc, mor) = stats(&pts[anatomy::lm194::MOUTH]);
        (elc, elr, erc, err, moc, mor)
    } else if face.landmarks.len() == anatomy::lm106::COUNT
        && face.landmarks.iter().flatten().all(|v| v.is_finite())
    {
        let (elc, elr) = stats(&face.landmarks[anatomy::lm106::LEFT_EYE]);
        let (erc, err) = stats(&face.landmarks[anatomy::lm106::RIGHT_EYE]);
        let (moc, mor) = stats(&face.landmarks[anatomy::lm106::MOUTH]);
        (elc, elr, erc, err, moc, mor)
    } else {
        return None;
    };
    if elr <= 0.0 || err <= 0.0 || mor <= 0.0 {
        return None;
    }
    Some(FaceRegions {
        eye_l: [elc[0], elc[1], elr * 1.15],
        eye_r: [erc[0], erc[1], err * 1.15],
        mouth: [moc[0], moc[1], mor * 1.25, mor * 0.75],
    })
}

/// Convert engine f16 RGBA pixels to an rgb8 image (analysis input).
pub fn f16_to_rgb8(width: u32, height: u32, px: &[u8]) -> image::RgbImage {
    let mut img = image::RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let i = ((y * width + x) * 8) as usize;
            let r = half::f16::from_le_bytes([px[i], px[i + 1]]).to_f32();
            let g = half::f16::from_le_bytes([px[i + 2], px[i + 3]]).to_f32();
            let b = half::f16::from_le_bytes([px[i + 4], px[i + 5]]).to_f32();
            img.put_pixel(
                x,
                y,
                image::Rgb([
                    (r.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                    (g.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                    (b.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8,
                ]),
            );
        }
    }
    img
}
