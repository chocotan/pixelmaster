//! MODNet photographic portrait matting (single input, single alpha output).
//! Runs at analysis resolution (32-aligned, long edge capped) so the alpha
//! keeps hair-level edge detail the 512px SCHP parser cannot produce.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

/// Long-edge cap for the matting run; MODNet is fully convolutional and
/// generalises beyond its 512 training size, finer input = finer edges.
const MAX_EDGE: u32 = 768;

pub struct Matting {
    session: Session,
}

impl Matting {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("load matting model {model_path}: {e:?}"))?;
        Ok(Self { session })
    }

    /// Alpha matte (0..255) at the model run resolution (32-aligned, <= MAX_EDGE).
    pub fn matte(&mut self, img: &image::RgbImage) -> Result<(u32, u32, Vec<u8>)> {
        let (iw, ih) = img.dimensions();
        let scale = (MAX_EDGE as f32 / iw.max(ih) as f32).min(1.0);
        let align = |v: f32| (((v * scale).max(32.0) as u32 + 31) / 32) * 32;
        let (w, h) = (align(iw as f32), align(ih as f32));
        let resized = image::imageops::resize(img, w, h, image::imageops::FilterType::Triangle);
        let mut input = Array4::<f32>::zeros((1, 3, h as usize, w as usize));
        for y in 0..h {
            for x in 0..w {
                let p = resized.get_pixel(x, y).0;
                for ch in 0..3 {
                    // MODNet preprocessing: [0,1] -> [-1,1]
                    input[[0, ch, y as usize, x as usize]] = p[ch] as f32 / 127.5 - 1.0;
                }
            }
        }
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|e| anyhow::anyhow!("matting run: {e:?}"))?;
        let (_, value) = outputs.iter().next().context("matting has no output")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        anyhow::ensure!(
            data.len() == w as usize * h as usize,
            "unexpected matting output {dims:?} for {w}x{h}"
        );
        let alpha = data
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok((w, h, alpha))
    }
}

/// Binary dilation (max filter) via two separable sliding-window passes.
pub fn dilate_max(plane: &[u8], width: usize, height: usize, radius: usize) -> Vec<u8> {
    let mut temp = vec![0u8; plane.len()];
    let mut out = vec![0u8; plane.len()];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(width - 1);
            let mut best = 0u8;
            for xx in lo..=hi {
                best = best.max(plane[row + xx]);
            }
            temp[row + x] = best;
        }
    }
    for y in 0..height {
        let lo = y.saturating_sub(radius);
        let hi = (y + radius).min(height - 1);
        for x in 0..width {
            let mut best = 0u8;
            for yy in lo..=hi {
                best = best.max(temp[yy * width + x]);
            }
            out[y * width + x] = best;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dilate_expands_bright_pixels_by_radius() {
        let mut plane = vec![0u8; 25];
        plane[2 * 5 + 2] = 200; // center of 5x5
        let out = dilate_max(&plane, 5, 5, 1);
        assert_eq!(out[2 * 5 + 2], 200);
        assert_eq!(out[1 * 5 + 1], 200); // diagonal neighbor covered by square
        assert_eq!(out[0], 0);
    }
}
