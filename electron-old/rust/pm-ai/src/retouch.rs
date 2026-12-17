//! ModelScope DetectionUNet + RetouchingNet + ABPN face retouching.
//! Local repair runs on native-resolution face crops; ABPN predicts a 512px
//! curve map that is upsampled and applied to those native pixels. The curve
//! and detection threshold follow the upstream skin_retouching pipeline.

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
        let result = self.infer_roi(&roi)?;
        Ok((rect, result))
    }

    /// Repair an already cropped native-resolution face without rescaling its
    /// image content. Only the detection input and ABPN control map are resized.
    pub fn infer_roi(&mut self, roi: &RgbImage) -> Result<RgbImage> {
        let (width, height) = (roi.width() as usize, roi.height() as usize);
        anyhow::ensure!(width > 0 && height > 0, "empty retouch ROI");

        let detection_input = aligned_input(roi, DETECTION_SIZE, true);
        let detection_value = ort::value::Value::from_array(detection_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let keep = crate::session::SessionRunExt::run_shrunk(
            &mut self.detection,
            ort::inputs!["image" => detection_value],
            |error| anyhow::anyhow!("retouch detection: {error:?}"),
            |outputs| {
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
                Ok(detection_keep_mask(logits, width, height))
            },
        )?;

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
                let repair = crate::session::SessionRunExt::run_shrunk(
                    &mut self.inpainting,
                    ort::inputs!["retained" => retained_value, "keep_mask" => keep_value],
                    |error| anyhow::anyhow!("retouch inpainting: {error:?}"),
                    |outputs| {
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
                        Ok(repair.to_vec())
                    },
                )?;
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

        // Keep the normalized repaired tensor in float, as upstream does;
        // quantizing it before ABPN needlessly discards source detail.
        let abpn_input = Array4::from_shape_fn((1, 3, ABPN_SIZE, ABPN_SIZE), |(_, c, y, x)| {
            bilinear_planar(&local, width, height, c, x, y, ABPN_SIZE, ABPN_SIZE)
        });
        let abpn_value = ort::value::Value::from_array(abpn_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        crate::session::SessionRunExt::run_shrunk(
            &mut self.abpn,
            ort::inputs!["image" => abpn_value],
            |error| anyhow::anyhow!("retouch ABPN: {error:?}"),
            |outputs| {
                let (_, output) = outputs
                    .iter()
                    .next()
                    .context("retouch ABPN has no output")?;
                let (shape, mg) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                anyhow::ensure!(
                    shape.iter().map(|v| *v as usize).collect::<Vec<_>>() == [1, 3, ABPN_SIZE, ABPN_SIZE],
                    "unexpected retouch ABPN output"
                );
                Ok(apply_curve_map(&local, width, height, mg))
            },
        )
    }
}

pub(crate) fn crop_rect(width: u32, height: u32, bbox: &[f32; 4]) -> Result<[u32; 4]> {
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

#[cfg(test)]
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

// Upstream retouch_local uses sigmoid -> nearest resize -> thresholds .35/.5.
fn detection_keep_mask(logits: &[f32], width: usize, height: usize) -> Vec<f32> {
    (0..width * height)
        .map(|index| {
            let x = (index % width) * DETECTION_SIZE / width;
            let y = (index / width) * DETECTION_SIZE / height;
            let probability = 1.0 / (1.0 + (-logits[y * DETECTION_SIZE + x]).exp());
            if probability >= 0.5 {
                0.0
            } else if probability >= 0.35 {
                1.0 - probability
            } else {
                1.0
            }
        })
        .collect()
}

// Exactly the upstream 500x500 / 20px diffuse control-map border, sampled
// with align_corners=false. This fades the correction, never the source image.
fn diffuse_weight(x: usize, y: usize, width: usize, height: usize) -> f32 {
    let sample = |i: usize, n: usize| {
        let pos = ((i as f32 + 0.5) * 500.0 / n as f32 - 0.5).clamp(0.0, 499.0);
        let lo = pos.floor() as usize;
        (lo, (lo + 1).min(499), pos - lo as f32)
    };
    let (x0, x1, tx) = sample(x, width);
    let (y0, y1, ty) = sample(y, height);
    let edge = |i: usize| {
        if i <= 20 {
            i as f32 / 20.0
        } else if i > 480 {
            (500 - i) as f32 / 20.0
        } else {
            1.0
        }
    };
    let value = |xx, yy| edge(xx).min(edge(yy));
    let top = value(x0, y0) * (1.0 - tx) + value(x1, y0) * tx;
    let bottom = value(x0, y1) * (1.0 - tx) + value(x1, y1) * tx;
    top * (1.0 - ty) + bottom * ty
}

fn apply_curve_map(local: &[f32], width: usize, height: usize, mg: &[f32]) -> RgbImage {
    let plane = width * height;
    RgbImage::from_fn(width as u32, height as u32, |x, y| {
        let x = x as usize;
        let y = y as usize;
        let fade = diffuse_weight(x, y, width, height);
        image::Rgb(std::array::from_fn(|c| {
            let control = (bilinear_planar(mg, ABPN_SIZE, ABPN_SIZE, c, x, y, width, height)
                .clamp(0.0, 1.0)
                - 0.5)
                * fade
                + 0.5;
            let value = (local[c * plane + y * width + x] + 1.0) * 0.5;
            // predict_roi: a single learned per-channel quadratic, on native
            // pixels. No lowpass, second curve, luma boost or detail attenuation.
            let predicted = (1.0 - 2.0 * control) * value * value + 2.0 * control * value;
            (predicted * 255.0).clamp(0.0, 255.0) as u8
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_resize_and_thresholds_match_upstream() {
        let mut logits = vec![-20.0; DETECTION_SIZE * DETECTION_SIZE];
        // Nearest resize of 768px to 3px samples 0,256,512; never interpolate logits.
        logits[0] = (0.34f32 / 0.66).ln();
        logits[256] = (0.4f32 / 0.6).ln();
        logits[512] = (0.6f32 / 0.4).ln();
        let keep = detection_keep_mask(&logits, 3, 1);
        assert_eq!(keep[0], 1.0);
        assert!((keep[1] - 0.6).abs() < 1e-6);
        assert_eq!(keep[2], 0.0);
    }

    #[test]
    fn neutral_curve_preserves_native_high_frequency_detail() {
        let (w, h) = (79, 83);
        let mut local = vec![0.0; w * h * 3];
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let v = if (x + y + c) % 2 == 0 { 56u8 } else { 208u8 };
                    local[c * w * h + y * w + x] = v as f32 / 127.5 - 1.0;
                }
            }
        }
        let out = apply_curve_map(&local, w, h, &vec![0.5; ABPN_SIZE * ABPN_SIZE * 3]);
        for (i, pixel) in out.pixels().enumerate() {
            for c in 0..3 {
                let expected = if (i % w + i / w + c) % 2 == 0 {
                    56i16
                } else {
                    208i16
                };
                assert!(
                    (pixel[c] as i16 - expected).abs() <= 1,
                    "curve blurred native detail at {i}"
                );
            }
        }
    }

    #[test]
    fn learned_curve_is_single_quadratic_and_fades_at_crop_border() {
        let (w, h) = (500, 500);
        let local = vec![0.0; w * h * 3]; // image=.5
        let mg = vec![0.75; ABPN_SIZE * ABPN_SIZE * 3];
        let out = apply_curve_map(&local, w, h, &mg);
        assert_eq!(out.get_pixel(250, 250).0, [159; 3]); // .625 * 255, trunc
        assert_eq!(out.get_pixel(0, 250).0, [127; 3]); // no correction at boundary
        assert_eq!(out.get_pixel(250, 0).0, [127; 3]);
    }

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
