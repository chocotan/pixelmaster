//! Sapiens2-1B human image matting: static 768x1024 input, model
//! preprocessing, and the 4th output channel as alpha (0..255).

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

const WIDTH: u32 = 768;
const HEIGHT: u32 = 1024;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];

pub struct Matting {
    session: Session,
}

impl Matting {
    pub fn new(model_path: &str) -> Result<Self> {
        Ok(Self {
            session: crate::session::pm_session(model_path)?,
        })
    }

    /// Alpha matte (0..255) at 768x1024 model resolution.
    pub fn matte(&mut self, img: &image::RgbImage) -> Result<(u32, u32, Vec<u8>)> {
        let resized =
            image::imageops::resize(img, WIDTH, HEIGHT, image::imageops::FilterType::Triangle);
        let mut input = Array4::<f32>::zeros((1, 3, HEIGHT as usize, WIDTH as usize));
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let p = resized.get_pixel(x, y).0;
                for ch in 0..3 {
                    input[[0, ch, y as usize, x as usize]] = (p[ch] as f32 - MEAN[ch]) / STD[ch];
                }
            }
        }
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let data: Vec<f32> = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![value],
            |e| anyhow::anyhow!("sapiens2 matting run: {e:?}"),
            |outputs| {
                let (_, value) = outputs
                    .iter()
                    .next()
                    .context("sapiens2 matting has no output")?;
                let (shape, data) = value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
                anyhow::ensure!(
                    dims.len() == 4
                        && dims[1] >= 4
                        && dims[2] == HEIGHT as usize
                        && dims[3] == WIDTH as usize,
                    "unexpected sapiens2 matting output {dims:?}"
                );
                anyhow::ensure!(
                    data.len() == 4 * WIDTH as usize * HEIGHT as usize,
                    "unexpected sapiens2 matting output length {}",
                    data.len()
                );
                Ok(data.to_vec())
            },
        )?;
        let plane = WIDTH as usize * HEIGHT as usize;
        let alpha = data[3 * plane..4 * plane]
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok((WIDTH, HEIGHT, alpha))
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
