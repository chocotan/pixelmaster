//! Monocular relative depth estimation via Depth Anything V2 Small ONNX (Apache-2.0).
//!
//! Used by the automatic passerby detector to separate close foreground main subjects
//! from distant background passersby.

use anyhow::{Context, Result};
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;

const INPUT_SIZE: u32 = 518; // 37 * 14 (ViT patch multiple)
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Relative proximity map normalized to `[0, 1]` where `1.0` = closest to camera.
#[derive(Debug, Clone)]
pub struct DepthMap {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
}

impl DepthMap {
    /// Sample median proximity inside a normalized `[x1, y1, x2, y2]` bounding box.
    pub fn median_in_box(&self, bbox_norm: [f32; 4]) -> f32 {
        let x0 = ((bbox_norm[0].clamp(0.0, 1.0) * self.width as f32).floor() as u32)
            .min(self.width.saturating_sub(1));
        let y0 = ((bbox_norm[1].clamp(0.0, 1.0) * self.height as f32).floor() as u32)
            .min(self.height.saturating_sub(1));
        let x1 = ((bbox_norm[2].clamp(0.0, 1.0) * self.width as f32).ceil() as u32)
            .clamp(x0 + 1, self.width);
        let y1 = ((bbox_norm[3].clamp(0.0, 1.0) * self.height as f32).ceil() as u32)
            .clamp(y0 + 1, self.height);

        // Focus on the central 60% horizontally and upper 65% vertically (head/torso, less background leakage)
        let bw = x1 - x0;
        let bh = y1 - y0;
        let sx0 = x0 + bw / 5;
        let sx1 = (x1 - bw / 5).max(sx0 + 1);
        let sy0 = y0 + bh / 12;
        let sy1 = (y0 + (bh * 7) / 10).max(sy0 + 1).min(y1);

        let step_x = ((sx1 - sx0) / 16).max(1);
        let step_y = ((sy1 - sy0) / 16).max(1);
        let mut samples = Vec::with_capacity(256);
        let mut y = sy0;
        while y < sy1 {
            let row = (y * self.width) as usize;
            let mut x = sx0;
            while x < sx1 {
                samples.push(self.values[row + x as usize]);
                x += step_x;
            }
            y += step_y;
        }
        if samples.is_empty() {
            return 0.5;
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        // 65th percentile favors the actual foreground body over background gaps inside the box
        samples[(samples.len() * 65) / 100]
    }
}

pub struct DepthEstimator {
    session: Session,
}

impl DepthEstimator {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)
            .with_context(|| format!("load Depth Anything V2 {model_path}"))?;
        Ok(Self { session })
    }

    pub fn estimate(&mut self, image: &RgbImage) -> Result<DepthMap> {
        anyhow::ensure!(image.width() > 0 && image.height() > 0, "empty image for depth");
        let resized = image::imageops::resize(
            image,
            INPUT_SIZE,
            INPUT_SIZE,
            image::imageops::FilterType::Triangle,
        );
        let mut input = Array4::<f32>::zeros((1, 3, INPUT_SIZE as usize, INPUT_SIZE as usize));
        for y in 0..INPUT_SIZE as usize {
            for x in 0..INPUT_SIZE as usize {
                let px = resized.get_pixel(x as u32, y as u32).0;
                for c in 0..3 {
                    input[[0, c, y, x]] = (px[c] as f32 / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
        let val = ort::value::Value::from_array(input)
            .map_err(|e| anyhow::anyhow!("depth input: {e:?}"))?;
        let (shape, data) = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["pixel_values" => val],
            |e| anyhow::anyhow!("depth run: {e:?}"),
            |outputs| {
                let (_, out_val) = outputs.iter().next().context("depth model produced no output")?;
                let (shape, data) = out_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("depth output: {e:?}"))?;
                Ok((shape.iter().copied().collect::<Vec<_>>(), data.to_vec()))
            },
        )?;
        anyhow::ensure!(shape.len() == 3, "unexpected depth shape {shape:?}");
        let h = shape[1] as u32;
        let w = shape[2] as u32;

        // Robust percentile normalization [p2, p98] -> [0, 1] (higher = closer to camera)
        let mut sorted: Vec<f32> = data.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return Ok(DepthMap {
                width: w,
                height: h,
                values: vec![0.5; (w * h) as usize],
            });
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let lo = sorted[(sorted.len() * 2) / 100];
        let hi = sorted[((sorted.len() * 98) / 100).min(sorted.len() - 1)];
        let span = (hi - lo).max(1e-5);
        let values = data
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    ((v - lo) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect();
        Ok(DepthMap {
            width: w,
            height: h,
            values,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_depth_prefers_closer_center_subject() {
        let w = 100u32;
        let h = 100u32;
        let mut values = vec![0.1f32; (w * h) as usize];
        for y in 20..80 {
            for x in 30..70 {
                values[(y * w + x) as usize] = 0.9;
            }
        }
        let dm = DepthMap { width: w, height: h, values };
        assert!(dm.median_in_box([0.3, 0.2, 0.7, 0.8]) > 0.85);
        assert!(dm.median_in_box([0.0, 0.0, 0.2, 0.3]) < 0.2);
    }
}
