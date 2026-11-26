//! Cached ModelScope DetectionUNet + RetouchingNet + ABPN face retouching.

use anyhow::{Context, Result};
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;

const DETECTION_SIZE: usize = 768;
const PATCH_CORE: usize = 512;
const PATCH_PADDING: isize = 32;
const PATCH_SIZE: usize = PATCH_CORE + PATCH_PADDING as usize * 2;
const ABPN_SIZE: usize = 512;

#[derive(Debug, Clone)]
pub struct RetouchPatch {
    pub source_rect: [u32; 4],
    pub rgba: Vec<u8>,
}

pub struct SkinRetoucher {
    detection: Session,
    inpainting: Session,
    abpn: Session,
}

impl SkinRetoucher {
    pub fn new(detection: &str, inpainting: &str, abpn: &str) -> Result<Self> {
        Ok(Self {
            detection: crate::session::pm_session(detection)?,
            inpainting: crate::session::pm_session(inpainting)?,
            abpn: crate::session::pm_session(abpn)?,
        })
    }

    pub fn infer(&mut self, image: &RgbImage, bbox: &[f32; 4]) -> Result<([u32; 4], RgbImage)> {
        let rect = crop_rect(image.width(), image.height(), bbox)?;
        let roi = image::imageops::crop_imm(image, rect[0], rect[1], rect[2], rect[3]).to_image();
        let (width, height) = (roi.width() as usize, roi.height() as usize);

        let detection_input = aligned_input(&roi, DETECTION_SIZE, true);
        let detection_value = ort::value::Value::from_array(detection_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let outputs = self
            .detection
            .run(ort::inputs!["image" => detection_value])
            .map_err(|error| anyhow::anyhow!("retouch detection: {error:?}"))?;
        let (_, output) = outputs
            .iter()
            .next()
            .context("retouch detection has no output")?;
        let (shape, logits) = output
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        anyhow::ensure!(
            shape
                .iter()
                .map(|value| *value as usize)
                .collect::<Vec<_>>()
                == [1, 1, DETECTION_SIZE, DETECTION_SIZE],
            "unexpected retouch detection output"
        );
        let keep = (0..width * height)
            .map(|index| {
                let x = index % width;
                let y = index / width;
                let logit =
                    bilinear_planar(logits, DETECTION_SIZE, DETECTION_SIZE, 0, x, y, width, height);
                let probability = 1.0 / (1.0 + (-logit).exp());
                let t = ((probability - 0.28) / (0.52 - 0.28)).clamp(0.0, 1.0);
                let blemish_w = t * t * (3.0 - 2.0 * t);
                1.0 - blemish_w
            })
            .collect::<Vec<_>>();
        drop(outputs);

        let mut local = vec![0.0f32; width * height * 3];
        let rows = height.div_ceil(PATCH_CORE);
        let columns = width.div_ceil(PATCH_CORE);
        for row in 0..rows {
            for column in 0..columns {
                let mut retained = Array4::<f32>::zeros((1, 3, PATCH_SIZE, PATCH_SIZE));
                let mut keep_input = Array4::<f32>::zeros((1, 1, PATCH_SIZE, PATCH_SIZE));
                for py in 0..PATCH_SIZE {
                    let source_y = row as isize * PATCH_CORE as isize + py as isize - PATCH_PADDING;
                    if !(0..height as isize).contains(&source_y) {
                        continue;
                    }
                    for px in 0..PATCH_SIZE {
                        let source_x =
                            column as isize * PATCH_CORE as isize + px as isize - PATCH_PADDING;
                        if !(0..width as isize).contains(&source_x) {
                            continue;
                        }
                        let index = source_y as usize * width + source_x as usize;
                        keep_input[[0, 0, py, px]] = keep[index];
                        let pixel = roi.get_pixel(source_x as u32, source_y as u32).0;
                        for channel in 0..3 {
                            retained[[0, channel, py, px]] =
                                (pixel[channel] as f32 / 127.5 - 1.0) * keep[index];
                        }
                    }
                }
                let retained_value = ort::value::Value::from_array(retained)
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                let keep_value = ort::value::Value::from_array(keep_input)
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                let outputs = self
                    .inpainting
                    .run(ort::inputs!["retained" => retained_value, "keep_mask" => keep_value])
                    .map_err(|error| anyhow::anyhow!("retouch inpainting: {error:?}"))?;
                let (_, output) = outputs
                    .iter()
                    .next()
                    .context("retouch inpainting has no output")?;
                let (shape, repair) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                anyhow::ensure!(
                    shape
                        .iter()
                        .map(|value| *value as usize)
                        .collect::<Vec<_>>()
                        == [1, 3, PATCH_SIZE, PATCH_SIZE],
                    "unexpected retouch inpainting output"
                );
                let repair_plane = PATCH_SIZE * PATCH_SIZE;
                for y in 0..PATCH_CORE.min(height - row * PATCH_CORE) {
                    for x in 0..PATCH_CORE.min(width - column * PATCH_CORE) {
                        let target = (row * PATCH_CORE + y) * width + column * PATCH_CORE + x;
                        let patch =
                            (y + PATCH_PADDING as usize) * PATCH_SIZE + x + PATCH_PADDING as usize;
                        let pixel = roi
                            .get_pixel(
                                (column * PATCH_CORE + x) as u32,
                                (row * PATCH_CORE + y) as u32,
                            )
                            .0;
                        for channel in 0..3 {
                            let retained = (pixel[channel] as f32 / 127.5 - 1.0) * keep[target];
                            local[channel * width * height + target] = retained
                                + (1.0 - keep[target]) * repair[channel * repair_plane + patch];
                        }
                    }
                }
            }
        }

        let local_u8 = planar_to_rgb(&local, width, height);
        let pore_sigma = (width.max(height) as f32 / 240.0).clamp(1.2, 3.2);
        let low_u8 = image::imageops::blur(&local_u8, pore_sigma);
        let abpn_input = normalized_resize_input(&local_u8, ABPN_SIZE);
        let abpn_value = ort::value::Value::from_array(abpn_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let outputs = self
            .abpn
            .run(ort::inputs!["image" => abpn_value])
            .map_err(|error| anyhow::anyhow!("retouch ABPN: {error:?}"))?;
        let (_, output) = outputs
            .iter()
            .next()
            .context("retouch ABPN has no output")?;
        let (shape, mg) = output
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        anyhow::ensure!(
            shape
                .iter()
                .map(|value| *value as usize)
                .collect::<Vec<_>>()
                == [1, 3, ABPN_SIZE, ABPN_SIZE],
            "unexpected retouch ABPN output"
        );
        let mut result = RgbImage::new(width as u32, height as u32);
        for y in 0..height {
            for x in 0..width {
                let diffuse_x = ((x as f32 + 0.5) / width as f32 / 0.04)
                    .min(((width - x) as f32 - 0.5) / width as f32 / 0.04);
                let diffuse_y = ((y as f32 + 0.5) / height as f32 / 0.04)
                    .min(((height - y) as f32 - 0.5) / height as f32 / 0.04);
                let diffuse = diffuse_x.min(diffuse_y).clamp(0.0, 1.0);
                let source = local_u8.get_pixel(x as u32, y as u32).0;
                let low_px = low_u8.get_pixel(x as u32, y as u32).0;
                let dm = [
                    bilinear_planar(mg, ABPN_SIZE, ABPN_SIZE, 0, x, y, width, height) - 0.5,
                    bilinear_planar(mg, ABPN_SIZE, ABPN_SIZE, 1, x, y, width, height) - 0.5,
                    bilinear_planar(mg, ABPN_SIZE, ABPN_SIZE, 2, x, y, width, height) - 0.5,
                ];
                let dm_luma = 0.299 * dm[0] + 0.587 * dm[1] + 0.114 * dm[2];
                let mut pixel = [0u8; 3];
                for channel in 0..3 {
                    let dm_chroma = dm[channel] - dm_luma;
                    let delta = (1.35 * dm_luma + 0.85 * dm_chroma) * diffuse;
                    let m1 = (0.5 + delta).clamp(0.06, 0.94);
                    let m2 = (0.5 + 0.42 * delta).clamp(0.12, 0.88);
                    let value = source[channel] as f32 / 255.0;
                    let base = low_px[channel] as f32 / 255.0;
                    let pore_detail = (value - base).clamp(-0.12, 0.12);
                    let b1 = (1.0 - 2.0 * m1) * base * base + 2.0 * m1 * base;
                    let b2 = (1.0 - 2.0 * m2) * b1 * b1 + 2.0 * m2 * b1;
                    let predicted = b2 + pore_detail * 0.92;
                    pixel[channel] = (predicted.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                result.put_pixel(x as u32, y as u32, image::Rgb(pixel));
            }
        }
        Ok((rect, result))
    }
}

fn crop_rect(width: u32, height: u32, bbox: &[f32; 4]) -> Result<[u32; 4]> {
    let side = ((bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) * 1.5)
        .round()
        .max(1.0);
    let cx = (bbox[0] + bbox[2]) * 0.5;
    let cy = (bbox[1] + bbox[3]) * 0.5;
    let x0 = (cx - side * 0.5).floor().clamp(0.0, width as f32) as u32;
    let y0 = (cy - side * 0.5).floor().clamp(0.0, height as f32) as u32;
    let x1 = (cx + side * 0.5).ceil().clamp(0.0, width as f32) as u32;
    let y1 = (cy + side * 0.5).ceil().clamp(0.0, height as f32) as u32;
    anyhow::ensure!(x1 > x0 && y1 > y0, "empty retouch ROI");
    Ok([x0, y0, x1 - x0, y1 - y0])
}

fn aligned_input(image: &RgbImage, size: usize, align_corners: bool) -> Array4<f32> {
    let mut output = Array4::<f32>::zeros((1, 3, size, size));
    let (width, height) = image.dimensions();
    for y in 0..size {
        let sy = if align_corners && size > 1 {
            y as f32 * (height - 1) as f32 / (size - 1) as f32
        } else {
            ((y as f32 + 0.5) * height as f32 / size as f32 - 0.5).max(0.0)
        };
        for x in 0..size {
            let sx = if align_corners && size > 1 {
                x as f32 * (width - 1) as f32 / (size - 1) as f32
            } else {
                ((x as f32 + 0.5) * width as f32 / size as f32 - 0.5).max(0.0)
            };
            let pixel = bilinear_rgb(image, sx, sy);
            for channel in 0..3 {
                output[[0, channel, y, x]] = pixel[channel] / 127.5 - 1.0;
            }
        }
    }
    output
}

fn normalized_resize_input(image: &RgbImage, size: usize) -> Array4<f32> {
    aligned_input(image, size, false)
}

fn bilinear_rgb(image: &RgbImage, x: f32, y: f32) -> [f32; 3] {
    let x = x.clamp(0.0, image.width().saturating_sub(1) as f32);
    let y = y.clamp(0.0, image.height().saturating_sub(1) as f32);
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = (
        (x0 + 1).min(image.width() - 1),
        (y0 + 1).min(image.height() - 1),
    );
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let (a, b, c, d) = (
        image.get_pixel(x0, y0).0,
        image.get_pixel(x1, y0).0,
        image.get_pixel(x0, y1).0,
        image.get_pixel(x1, y1).0,
    );
    std::array::from_fn(|channel| {
        let top = a[channel] as f32 * (1.0 - tx) + b[channel] as f32 * tx;
        let bottom = c[channel] as f32 * (1.0 - tx) + d[channel] as f32 * tx;
        top * (1.0 - ty) + bottom * ty
    })
}

fn bilinear_planar(
    data: &[f32],
    sw: usize,
    sh: usize,
    channel: usize,
    x: usize,
    y: usize,
    dw: usize,
    dh: usize,
) -> f32 {
    let sx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
    let sy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
    let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(sw - 1), (y0 + 1).min(sh - 1));
    let (tx, ty) = (sx - x0 as f32, sy - y0 as f32);
    let base = channel * sw * sh;
    let top = data[base + y0 * sw + x0] * (1.0 - tx) + data[base + y0 * sw + x1] * tx;
    let bottom = data[base + y1 * sw + x0] * (1.0 - tx) + data[base + y1 * sw + x1] * tx;
    top * (1.0 - ty) + bottom * ty
}

fn planar_to_rgb(data: &[f32], width: usize, height: usize) -> RgbImage {
    let plane = width * height;
    RgbImage::from_fn(width as u32, height as u32, |x, y| {
        let index = y as usize * width + x as usize;
        image::Rgb(std::array::from_fn(|channel| {
            ((data[channel * plane + index] + 1.0) * 127.5)
                .round()
                .clamp(0.0, 255.0) as u8
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_uses_official_one_point_five_square_and_clips() {
        assert_eq!(
            crop_rect(100, 80, &[10.0, 10.0, 50.0, 30.0]).unwrap(),
            [0, 0, 60, 50]
        );
    }

    #[test]
    fn planar_round_trip_is_bounded() {
        let image = planar_to_rgb(&[-1.0, 0.0, 1.0], 1, 1);
        assert_eq!(image.get_pixel(0, 0).0, [0, 128, 255]);
    }
}
