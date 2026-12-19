//! D-FINE-S person-only queries in proxy pixel coordinates.
use crate::session::{pm_session_strict_fp32, SessionRunExt};
use anyhow::{ensure, Context, Result};
use image::RgbImage;
use ort::{session::Session, value::TensorRef};
use serde::Serialize;

pub const MODEL_FILENAME: &str = "person_detector_dfine_s_obj2coco_fp16_folded.onnx";
pub const MAX_DETECTIONS: usize = pm_render_contract::semantics::PERSON_SLOTS;
pub const REMOVAL_THRESHOLD: f32 = 0.20;
const SIZE: usize = 640;
const QUERIES: usize = 300;
const NMS_IOU: f32 = 0.65;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[repr(u8)]
pub enum DetectionSource {
    Detector = 0,
    FaceSynthesis = 1,
    SemanticRescue = 2,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PersonBox {
    pub bbox: [f32; 4],
    pub score: f32,
    pub source: DetectionSource,
}

pub struct PersonDetector {
    session: Session,
}

impl PersonDetector {
    pub fn new(path: &str) -> Result<Self> {
        Ok(Self::from_session(pm_session_strict_fp32(path, false)?))
    }

    pub(crate) fn from_session(session: Session) -> Self {
        Self { session }
    }

    pub(crate) fn session(&self) -> &Session {
        &self.session
    }

    pub fn detect(&mut self, image: &RgbImage) -> Result<Vec<PersonBox>> {
        self.infer(image, 0.30)
    }

    pub fn detect_for_removal(&mut self, image: &RgbImage) -> Result<Vec<PersonBox>> {
        self.infer(image, REMOVAL_THRESHOLD)
    }

    fn infer(&mut self, image: &RgbImage, threshold: f32) -> Result<Vec<PersonBox>> {
        ensure!(
            image.width() > 0 && image.height() > 0,
            "empty detector image"
        );
        let input = prepare_input(image);
        let images = TensorRef::from_array_view(([1, 3, SIZE, SIZE], input.as_slice()))?;
        self.session.run_shrunk(
            ort::inputs!["images" => images],
            |e| anyhow::anyhow!("D-FINE-S run: {e:?}"),
            |outputs| {
                ensure!(outputs.len() == 2, "D-FINE-S requires boxes and scores");
                let (bs, boxes) = outputs
                    .get("boxes")
                    .context("missing boxes")?
                    .try_extract_tensor::<f32>()?;
                let (ss, scores) = outputs
                    .get("scores")
                    .context("missing scores")?
                    .try_extract_tensor::<f32>()?;
                ensure!(
                    bs[..] == [1, QUERIES as i64, 4] && ss[..] == [1, QUERIES as i64],
                    "unexpected detector shapes: {bs:?}, {ss:?}"
                );
                ensure!(
                    boxes.iter().all(|v| v.is_finite()),
                    "non-finite detector box"
                );
                ensure!(
                    scores.iter().all(|v| (0.0..=1.0).contains(v)),
                    "invalid detector probability"
                );
                Ok(decode(boxes, scores, image.dimensions(), threshold))
            },
        )
    }
}

// OpenCV INTER_LINEAR on RGB8 uses 11-bit weights and truncates each vertical
// contribution before the final rounding. An antialiased resize changes queries.
fn axis(len: u32) -> [(u32, u32, u32); SIZE] {
    std::array::from_fn(|i| {
        let p = (((i as f64 + 0.5) * len as f64 / SIZE as f64 - 0.5) as f32)
            .clamp(0.0, (len - 1) as f32);
        let a = p as u32;
        (
            a,
            (a + 1).min(len - 1),
            (p.fract() * 2048.0).round_ties_even() as u32,
        )
    })
}

fn prepare_input(image: &RgbImage) -> Vec<f32> {
    let xs = axis(image.width());
    let mut input = vec![0.0; 3 * SIZE * SIZE];
    for (y, (y0, y1, fy)) in axis(image.height()).into_iter().enumerate() {
        for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
            let row = |j, c: usize| {
                let a = image.get_pixel(x0, j)[c] as u32;
                let b = image.get_pixel(x1, j)[c] as u32;
                (a * (2048 - fx) + b * fx) >> 4
            };
            for c in 0..3 {
                let top = (row(y0, c) * (2048 - fy)) >> 16;
                let bottom = (row(y1, c) * fy) >> 16;
                input[(c * SIZE + y) * SIZE + x] = ((top + bottom + 2) >> 2) as f32 / 255.0;
            }
        }
    }
    input
}

pub(crate) fn decode(
    boxes: &[f32],
    scores: &[f32],
    (width, height): (u32, u32),
    threshold: f32,
) -> Vec<PersonBox> {
    let (w, h) = (width as f32, height as f32);
    let mut candidates = Vec::new();
    for (b, &score) in boxes.chunks_exact(4).zip(scores) {
        if score < threshold {
            continue;
        }
        let (dx, dy) = (b[2] * 0.5, b[3] * 0.5);
        let bbox = [
            (b[0] - dx).clamp(0.0, 1.0) * w,
            (b[1] - dy).clamp(0.0, 1.0) * h,
            (b[0] + dx).clamp(0.0, 1.0) * w,
            (b[1] + dy).clamp(0.0, 1.0) * h,
        ];
        if bbox[2] - bbox[0] >= 2.0 && bbox[3] - bbox[1] >= 2.0 {
            candidates.push(PersonBox {
                bbox,
                score,
                source: DetectionSource::Detector,
            });
        }
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<PersonBox> = Vec::new();
    for candidate in candidates {
        if kept
            .iter()
            .all(|p| crate::scrfd::iou(&candidate.bbox, &p.bbox) <= NMS_IOU)
        {
            kept.push(candidate);
            if kept.len() == MAX_DETECTIONS {
                break;
            }
        }
    }
    kept
}
