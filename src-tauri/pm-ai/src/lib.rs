//! PixelMaster AI analysis layer — CPU ONNX inference at import/select time.
//!
//! M2 models: SCRFD (face detect + 5 kps). All inference runs off the render
//! path on downscaled mips; editing itself does zero inference (AIContext).

use serde::{Deserialize, Serialize};

#[cfg(feature = "native-capi")]
pub mod native_capi;

pub mod analyzer;
pub mod body_parser;
pub mod inpaint;
pub mod denoise;
pub mod landmark;
pub mod matting;
pub mod model_manifest;
pub mod parser;
pub mod pose;
pub mod reconcile;
pub mod retouch;
pub mod scrfd;
pub mod session;
pub mod tensor_boundary;
pub mod warp;

/// One detected face, coordinates in source-image pixels.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Face {
    /// [x1, y1, x2, y2]
    pub bbox: [f32; 4],
    pub score: f32,
    /// 5 keypoints (left eye, right eye, nose, left mouth corner, right mouth corner)
    pub kps: [[f32; 2]; 5],
    /// 106 dense landmarks (2d106det), same pixel space as bbox
    #[serde(default)]
    pub landmarks: Vec<[f32; 2]>,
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

/// Derived facial regions (uv-normalized at upload time by caller):
/// eye_l = [cx,cy,r], eye_r = [cx,cy,r], mouth = [cx,cy,rx,ry].
/// Clusters 106 landmarks around SCRFD 5 kps anchors — robust to the
/// model's index layout since we never rely on fixed indices.
pub fn derive_regions(face: &Face) -> Option<FaceRegions> {
    if face.landmarks.len() < 100 {
        return None;
    }
    let bw = (face.bbox[2] - face.bbox[0]).max(1.0);
    let cluster = |cx: f32, cy: f32, r: f32| -> Vec<[f32; 2]> {
        face.landmarks
            .iter()
            .copied()
            .filter(|p| (p[0] - cx).hypot(p[1] - cy) < r)
            .collect()
    };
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
    let eye_r = bw * 0.22;
    let el = cluster(face.kps[0][0], face.kps[0][1], eye_r);
    let er = cluster(face.kps[1][0], face.kps[1][1], eye_r);
    // mouth: near mouth-corner midpoint, below nose
    let mx = (face.kps[3][0] + face.kps[4][0]) / 2.0;
    let my = (face.kps[3][1] + face.kps[4][1]) / 2.0;
    let mo: Vec<[f32; 2]> = cluster(mx, my, bw * 0.24)
        .into_iter()
        .filter(|p| p[1] > face.kps[2][1])
        .collect();
    let (elc, elr) = stats(&el);
    let (erc, err) = stats(&er);
    let (moc, mor) = stats(&mo);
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
