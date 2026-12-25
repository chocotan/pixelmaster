use super::{
    assign_stable_person_ids, compute_reliability, PoseEstimator, PoseInstance,
    COCO_KEYPOINT_COUNT,
};
use crate::{
    person_detector::PersonBox,
    session::{pm_session_strict_fp32, SessionRunExt},
};
use anyhow::{ensure, Context, Result};
use image::RgbImage;
use ort::{
    session::{Session, SessionOutputs},
    value::TensorRef,
};

use super::POSE_MICROBATCH;
const WIDTH: usize = 192;
const HEIGHT: usize = 256;
const PLANE: usize = WIDTH * HEIGHT;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];
const SPLIT: usize = 2;
const X_BINS: usize = WIDTH * SPLIT;
const Y_BINS: usize = HEIGHT * SPLIT;

impl PoseEstimator {
    pub(crate) fn from_session(session: Session) -> Self {
        Self { session }
    }

    pub(crate) fn session(&self) -> &Session {
        &self.session
    }

    pub fn new(model_path: &str) -> Result<Self> {
        Ok(Self::from_session(pm_session_strict_fp32(
            model_path, false,
        )?))
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        Ok(Self::from_session(pm_session_strict_fp32(
            model_path, true,
        )?))
    }

    /// Estimate one pose per body box, with stable left-to-right person slots.
    pub fn estimate_for_boxes(
        &mut self,
        img: &RgbImage,
        boxes: &[PersonBox],
    ) -> Result<Vec<PoseInstance>> {
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(img.width() > 0 && img.height() > 0, "empty pose image");
        ensure!(
            boxes.len() <= usize::from(u8::MAX) + 1,
            "too many pose slots"
        );
        let mut poses = Vec::with_capacity(boxes.len());
        for batch in boxes.chunks(POSE_MICROBATCH) {
            self.estimate_batch(img, batch, &mut poses)?;
        }
        assign_stable_person_ids(&mut poses);
        Ok(poses)
    }

    fn estimate_batch(
        &mut self,
        img: &RgbImage,
        batch: &[PersonBox],
        poses: &mut Vec<PoseInstance>,
    ) -> Result<()> {
        let n = batch.len();
        let mut crops = Vec::with_capacity(n);
        let mut input = vec![0.0; n * 3 * PLANE];
        for (person, rgb) in batch.iter().zip(input.chunks_exact_mut(3 * PLANE)) {
            ensure!(person.score.is_finite(), "non-finite person score");
            let crop = Crop::new(person.bbox)?;
            crop.sample(img, rgb);
            crops.push(crop);
        }
        let tensor = TensorRef::from_array_view(([n, 3, HEIGHT, WIDTH], input.as_slice()))
            .context("RTMPose input tensor")?;
        self.session.run_shrunk(
            ort::inputs!["input" => tensor],
            |e| anyhow::anyhow!("RTMPose run: {e:?}"),
            |outputs| {
                ensure!(outputs.len() == 2, "RTMPose requires two SimCC outputs");
                let x = logits(outputs, "simcc_x", n, X_BINS)?;
                let y = logits(outputs, "simcc_y", n, Y_BINS)?;
                for (i, (person, crop)) in batch.iter().zip(crops).enumerate() {
                    let start = i * COCO_KEYPOINT_COUNT;
                    let keypoints = std::array::from_fn(|k| {
                        let j = start + k;
                        crop.decode(
                            &x[j * X_BINS..(j + 1) * X_BINS],
                            &y[j * Y_BINS..(j + 1) * Y_BINS],
                            img.dimensions(),
                        )
                    });
                    ensure!(
                        keypoints.iter().flatten().all(|v| v.is_finite()),
                        "non-finite pose keypoint"
                    );
                    poses.push(PoseInstance {
                        person_id: 0,
                        instance_id: None,
                        bbox: person.bbox,
                        score: person.score,
                        keypoints,
                        face_index: None,
                        reliability: compute_reliability(&keypoints),
                    });
                }
                Ok(())
            },
        )
    }
}

fn logits<'a>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
    n: usize,
    bins: usize,
) -> Result<&'a [f32]> {
    let (shape, values) = outputs
        .get(name)
        .with_context(|| format!("missing {name}"))?
        .try_extract_tensor::<f32>()
        .with_context(|| format!("{name} must be FP32"))?;
    ensure!(
        shape[..] == [n as i64, COCO_KEYPOINT_COUNT as i64, bins as i64]
            && values.len() == n * COCO_KEYPOINT_COUNT * bins,
        "unexpected {name} shape {shape:?}"
    );
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite {name}");
    Ok(values)
}

/// Inverse of the source-to-crop transform, shared by sampling and SimCC decoding.
struct Crop {
    step: f64,
    left: f64,
    top: f64,
}

impl Crop {
    fn new(bbox: [f32; 4]) -> Result<Self> {
        let [l, t, r, b] = bbox.map(f64::from);
        ensure!(
            bbox.iter().all(|v| v.is_finite()) && r > l && b > t,
            "invalid pose box {bbox:?}"
        );
        let scale = (WIDTH as f64 / (r - l)).min(HEIGHT as f64 / (b - t)) / 1.25;
        // Match invertAffineTransform's determinant and translation rounding.
        let step = scale * (1.0 / (scale * scale));
        Ok(Self {
            step,
            left: -step * (WIDTH as f64 * 0.5 - (l + r) * scale * 0.5),
            top: -step * (HEIGHT as f64 * 0.5 - (t + b) * scale * 0.5),
        })
    }

    fn sample(&self, img: &RgbImage, rgb: &mut [f32]) {
        let xs: [_; WIDTH] = std::array::from_fn(|u| u as f64 * self.step + self.left);
        for v in 0..HEIGHT {
            let y = v as f64 * self.step + self.top;
            for (u, &x) in xs.iter().enumerate() {
                let pixel = bilinear(img, x, y);
                for c in 0..3 {
                    rgb[c * PLANE + v * WIDTH + u] = (pixel[c] as f32 - MEAN[c]) / STD[c];
                }
            }
        }
    }

    fn decode(&self, x: &[f32], y: &[f32], (width, height): (u32, u32)) -> [f32; 3] {
        let (u, px) = peak(x);
        let (v, py) = peak(y);
        let x = u * self.step + self.left;
        let y = v * self.step + self.top;
        let confidence = if x >= 0.0 && x < width as f64 && y >= 0.0 && y < height as f64 {
            (px.max(0.0) * py.max(0.0)).sqrt().clamp(0.0, 1.0)
        } else {
            0.0
        };
        [x as f32, y as f32, confidence]
    }
}

fn bilinear(img: &RgbImage, x: f64, y: f64) -> [u8; 3] {
    let (ix, iy) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    if ix < -1 || iy < -1 || ix >= img.width() as i64 || iy >= img.height() as i64 {
        return [0; 3];
    }
    let at = |u: i64, v: i64| {
        img.get_pixel_checked(u as u32, v as u32)
            .map_or([0; 3], |p| p.0)
    };
    let (a, b) = (at(ix, iy), at(ix + 1, iy));
    let (c, d) = (at(ix, iy + 1), at(ix + 1, iy + 1));
    std::array::from_fn(|i| {
        let top = a[i] as f64 * (1.0 - fx) + b[i] as f64 * fx;
        let bottom = c[i] as f64 * (1.0 - fx) + d[i] as f64 * fx;
        (top * (1.0 - fy) + bottom * fy).round_ties_even() as u8
    })
}

fn peak(values: &[f32]) -> (f64, f32) {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    (best as f64 / SPLIT as f64, values[best])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_both_simcc_axes_and_inverse_crop() {
        let crop = Crop::new([75.0, 30.0, 125.0, 130.0]).unwrap();
        let mut x = [0.0; X_BINS];
        let mut y = [0.0; Y_BINS];
        x[WIDTH] = 0.9;
        y[HEIGHT] = 0.9;
        let point = crop.decode(&x, &y, (320, 160));
        assert!((point[0] - 100.0).abs() < 0.01);
        assert!((point[1] - 80.0).abs() < 0.01);
    }
}
