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
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|e| anyhow::anyhow!("sapiens2 matting run: {e:?}"))?;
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
        let plane = WIDTH as usize * HEIGHT as usize;
        let alpha = data[3 * plane..4 * plane]
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok((WIDTH, HEIGHT, alpha))
    }
}

/// Optional BiRefNet-Portrait foreground matting model (`[1, 3, 1024, 1024]` -> `[1, 1, 1024, 1024]`).
/// Provides razor-sharp sub-pixel foreground silhouettes that carve out enclosed
/// background holes (e.g. gaps between raised arms and head in V-sign poses) and fine hair edges.
pub struct BiRefNetMatting {
    session: Session,
}

impl BiRefNetMatting {
    const SIZE: u32 = 1024;
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    pub fn new(model_path: &str) -> Result<Self> {
        Ok(Self {
            session: crate::session::pm_session(model_path)?,
        })
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        Ok(Self {
            session: crate::session::pm_session_cpu(model_path)?,
        })
    }

    /// Infer 1024x1024 foreground alpha matte (0..255) and resize bilinearly to `(dst_w, dst_h)`.
    pub fn matte_to_size(
        &mut self,
        img: &image::RgbImage,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<Vec<u8>> {
        let size = Self::SIZE;
        let resized =
            image::imageops::resize(img, size, size, image::imageops::FilterType::Triangle);
        let mut input = Array4::<f32>::zeros((1, 3, size as usize, size as usize));
        for y in 0..size {
            for x in 0..size {
                let p = resized.get_pixel(x, y).0;
                for ch in 0..3 {
                    input[[0, ch, y as usize, x as usize]] =
                        (p[ch] as f32 / 255.0 - Self::MEAN[ch]) / Self::STD[ch];
                }
            }
        }
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|e| anyhow::anyhow!("birefnet matting run: {e:?}"))?;
        let (_, value) = outputs
            .iter()
            .next()
            .context("birefnet matting has no output")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        anyhow::ensure!(
            dims.len() == 4 && dims[1] >= 1 && dims[2] > 0 && dims[3] > 0,
            "unexpected birefnet output shape {dims:?}"
        );
        let (oh, ow) = (dims[2] as u32, dims[3] as u32);
        let plane = (oh as usize) * (ow as usize);
        let slice = &data[..plane];
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in slice {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let is_logits = min_v < -0.05 || max_v > 1.05;
        let alpha_raw: Vec<u8> = slice
            .iter()
            .map(|&v| {
                let p = if is_logits {
                    1.0 / (1.0 + (-v.clamp(-20.0, 20.0)).exp())
                } else {
                    v.clamp(0.0, 1.0)
                };
                (p * 255.0).round() as u8
            })
            .collect();
        if ow == dst_w && oh == dst_h {
            return Ok(alpha_raw);
        }
        let alpha_img = image::GrayImage::from_raw(ow, oh, alpha_raw)
            .context("birefnet alpha image extent mismatch")?;
        Ok(image::imageops::resize(
            &alpha_img,
            dst_w,
            dst_h,
            image::imageops::FilterType::Triangle,
        )
        .into_raw())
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
