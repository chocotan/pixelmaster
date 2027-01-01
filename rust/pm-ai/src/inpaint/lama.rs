//! Square model input, inference and restoration to the original crop.
use super::{dilate_disk_mask, grain::apply_adaptive_luma_grain, LamaInpaint};
use anyhow::{Context, Result};
use image::{GrayImage, RgbImage};
use ndarray::Array4;

pub(super) const SIZE: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ModelTransform {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl LamaInpaint {
    /// Run raw LaMa 512x512 inference and restore prediction + adaptive grain without compositing.
    pub(crate) fn predict_roi_rgb(
        &mut self,
        image: &RgbImage,
        mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
    ) -> Result<RgbImage> {
        anyhow::ensure!(
            image.dimensions() == mask.dimensions(),
            "LaMa image/mask dimensions differ"
        );
        anyhow::ensure!(image.width() > 0 && image.height() > 0, "empty LaMa ROI");
        anyhow::ensure!(mask.pixels().any(|pixel| pixel[0] > 0), "empty LaMa mask");

        let (model_image, model_mask, transform) = prepare_model_inputs(image, mask);
        let context_clean = pre_denoise_high_iso_context(&model_image, &model_mask);
        let (image_input, mask_input) = build_inputs(context_clean.as_ref(), &model_mask);
        let image_value = ort::value::Value::from_array(image_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let mask_value = ort::value::Value::from_array(mask_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let (dimensions, data) = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["image" => image_value, "mask" => mask_value],
            |error| anyhow::anyhow!("LaMa run: {error:?}"),
            |outputs| {
                let (_, output) = outputs.iter().next().context("LaMa model has no output")?;
                let (shape, data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                let dimensions: Vec<usize> = shape.iter().map(|value| *value as usize).collect();
                anyhow::ensure!(
                    dimensions == [1, 3, SIZE as usize, SIZE as usize],
                    "unexpected LaMa output {dimensions:?}"
                );
                Ok((dimensions, data.to_vec()))
            },
        )?;
        let _ = dimensions;
        let prediction_512 = output_to_rgb(&data);
        let mut prediction =
            restore_prediction(&prediction_512, image.width(), image.height(), transform);
        apply_adaptive_luma_grain(image, &mut prediction, mask, protect_mask);
        Ok(prediction)
    }
}

fn model_transform(width: u32, height: u32) -> ModelTransform {
    let scale = SIZE as f32 / width.max(height) as f32;
    let scaled_width = ((width as f32 * scale).round() as u32).clamp(1, SIZE);
    let scaled_height = ((height as f32 * scale).round() as u32).clamp(1, SIZE);
    ModelTransform {
        x: (SIZE - scaled_width) / 2,
        y: (SIZE - scaled_height) / 2,
        width: scaled_width,
        height: scaled_height,
    }
}

/// Conservative max-pool mask resampling: any source mask pixel `> 0` lights up its entire
/// corresponding target footprint so `Triangle`-filtered RGB bleed NEVER leaks outside the mask.
fn downsample_mask_conservative(mask: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    let (src_w, src_h) = mask.dimensions();
    let mut out = GrayImage::from_pixel(dst_w, dst_h, image::Luma([0]));
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return out;
    }
    let sx_scale = dst_w as f32 / src_w as f32;
    let sy_scale = dst_h as f32 / src_h as f32;
    for y in 0..src_h {
        for x in 0..src_w {
            if mask.get_pixel(x, y)[0] == 0 {
                continue;
            }
            let x0 = ((x as f32) * sx_scale).floor().max(0.0) as u32;
            let x1 = (((x + 1) as f32) * sx_scale).ceil().min(dst_w as f32) as u32;
            let y0 = ((y as f32) * sy_scale).floor().max(0.0) as u32;
            let y1 = (((y + 1) as f32) * sy_scale).ceil().min(dst_h as f32) as u32;
            let x_end = x1.max(x0 + 1).min(dst_w);
            let y_end = y1.max(y0 + 1).min(dst_h);
            for dy in y0..y_end {
                for dx in x0..x_end {
                    out.put_pixel(dx, dy, image::Luma([255]));
                }
            }
        }
    }
    out
}

/// Preserve ROI geometry inside the square model input.
/// Uses conservative max-pool mask downsampling + 3px model-space disk dilation so
/// `FilterType::Triangle` RGB downsampling never bleeds object borders outside `mask == 1`.
pub(super) fn prepare_model_inputs(
    image: &RgbImage,
    mask: &GrayImage,
) -> (RgbImage, GrayImage, ModelTransform) {
    let transform = model_transform(image.width(), image.height());
    let resized_image = image::imageops::resize(
        image,
        transform.width,
        transform.height,
        image::imageops::FilterType::Triangle,
    );
    let mut resized_mask = downsample_mask_conservative(mask, transform.width, transform.height);

    // Dilate by +3px in 512px model space to strictly cover Triangle filter support & edge halos,
    // unless the mask already covers almost the entire ROI.
    let fg_pixels = resized_mask.pixels().filter(|p| p[0] > 127).count();
    let total_pixels = (transform.width * transform.height).max(1) as usize;
    if fg_pixels > 0 && fg_pixels * 100 < total_pixels * 92 {
        resized_mask = dilate_disk_mask(&resized_mask, 3);
    }

    let mut model_image = RgbImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        let source_y = y
            .saturating_sub(transform.y)
            .min(transform.height.saturating_sub(1));
        for x in 0..SIZE {
            let source_x = x
                .saturating_sub(transform.x)
                .min(transform.width.saturating_sub(1));
            model_image.put_pixel(x, y, *resized_image.get_pixel(source_x, source_y));
        }
    }
    // Replicate edge mask values into letterbox bars matching `model_image` so holes touching
    // the ROI edge never leak 1D barcode streaks as valid background context into LaMa 2D FFC.
    let mut model_mask = GrayImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        let source_y = y
            .saturating_sub(transform.y)
            .min(transform.height.saturating_sub(1));
        for x in 0..SIZE {
            let source_x = x
                .saturating_sub(transform.x)
                .min(transform.width.saturating_sub(1));
            model_mask.put_pixel(x, y, *resized_mask.get_pixel(source_x, source_y));
        }
    }
    (model_image, model_mask, transform)
}

pub(super) fn restore_prediction(
    prediction: &RgbImage,
    width: u32,
    height: u32,
    transform: ModelTransform,
) -> RgbImage {
    let content = image::imageops::crop_imm(
        prediction,
        transform.x,
        transform.y,
        transform.width,
        transform.height,
    )
    .to_image();
    image::imageops::resize(
        &content,
        width,
        height,
        image::imageops::FilterType::Triangle,
    )
}

/// Edge-preserving context pre-denoise applied strictly to the model's unmasked 512×512
/// tensor copy under high-ISO noise (MAD >= 2.8) so FFC layers do not hallucinate periodic
/// Fourier grids. The untouched original `image` is retained for compositing and grain matching.
fn pre_denoise_high_iso_context<'a>(
    image: &'a RgbImage,
    mask: &GrayImage,
) -> std::borrow::Cow<'a, RgbImage> {
    let (w, h) = image.dimensions();
    if w < 16 || h < 16 {
        return std::borrow::Cow::Borrowed(image);
    }
    let mut diffs = Vec::with_capacity(((w * h) / 4) as usize);
    for y in (2..(h - 2)).step_by(2) {
        for x in (2..(w - 2)).step_by(2) {
            if mask.get_pixel(x, y)[0] > 127 {
                continue;
            }
            let lum = |px: u32, py: u32| -> f32 {
                let p = image.get_pixel(px, py).0;
                0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
            };
            let c = lum(x, y);
            let lap =
                (c - 0.25 * (lum(x - 1, y) + lum(x + 1, y) + lum(x, y - 1) + lum(x, y + 1))).abs();
            if lap < 28.0 {
                diffs.push(lap);
            }
        }
    }
    if diffs.len() < 64 {
        return std::borrow::Cow::Borrowed(image);
    }
    let mid = diffs.len() / 2;
    let (_, &mut median, _) = diffs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let noise_sigma = median * 1.4826 * 1.4;
    if noise_sigma < 2.8 {
        return std::borrow::Cow::Borrowed(image);
    }
    let range_sigma = (noise_sigma * 2.2).clamp(6.0, 24.0);
    let inv_two_r2 = -0.5 / (range_sigma * range_sigma);
    let mut filtered = image.clone();
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            if mask.get_pixel(x, y)[0] > 127 {
                continue;
            }
            let c = image.get_pixel(x, y).0;
            let cl = 0.299 * c[0] as f32 + 0.587 * c[1] as f32 + 0.114 * c[2] as f32;
            let mut acc = [0.0_f32; 3];
            let mut wsum = 0.0_f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = (x as i32 + dx) as u32;
                    let ny = (y as i32 + dy) as u32;
                    if mask.get_pixel(nx, ny)[0] > 127 {
                        continue;
                    }
                    let n = image.get_pixel(nx, ny).0;
                    let nl = 0.299 * n[0] as f32 + 0.587 * n[1] as f32 + 0.114 * n[2] as f32;
                    let dl = nl - cl;
                    let spatial = if dx == 0 && dy == 0 {
                        1.0
                    } else if dx == 0 || dy == 0 {
                        0.75
                    } else {
                        0.5
                    };
                    let weight = spatial * (dl * dl * inv_two_r2).exp();
                    for ch in 0..3 {
                        acc[ch] += n[ch] as f32 * weight;
                    }
                    wsum += weight;
                }
            }
            if wsum > 1e-4 {
                filtered.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        (acc[0] / wsum).round().clamp(0.0, 255.0) as u8,
                        (acc[1] / wsum).round().clamp(0.0, 255.0) as u8,
                        (acc[2] / wsum).round().clamp(0.0, 255.0) as u8,
                    ]),
                );
            }
        }
    }
    std::borrow::Cow::Owned(filtered)
}

/// Strictly zero RGB input wherever `mask == 1` (`image * (1 - mask)`), matching LaMa's
/// training contract so no leaked foreground pixel can trigger FFC object regeneration.
pub(super) fn build_inputs(image: &RgbImage, mask: &GrayImage) -> (Array4<f32>, Array4<f32>) {
    let mut image_input = Array4::<f32>::zeros((1, 3, SIZE as usize, SIZE as usize));
    let mut mask_input = Array4::<f32>::zeros((1, 1, SIZE as usize, SIZE as usize));
    for y in 0..SIZE {
        for x in 0..SIZE {
            let is_masked = mask.get_pixel(x, y)[0] > 127;
            if is_masked {
                mask_input[[0, 0, y as usize, x as usize]] = 1.0;
            } else {
                let pixel = image.get_pixel(x, y).0;
                for channel in 0..3 {
                    image_input[[0, channel, y as usize, x as usize]] =
                        pixel[channel] as f32 / 255.0;
                }
            }
        }
    }
    (image_input, mask_input)
}

pub(super) fn output_to_rgb(data: &[f32]) -> RgbImage {
    let plane = (SIZE * SIZE) as usize;
    let mut image = RgbImage::new(SIZE, SIZE);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let index = (y * SIZE + x) as usize;
            image.put_pixel(
                x,
                y,
                image::Rgb([
                    data[index].round().clamp(0.0, 255.0) as u8,
                    data[plane + index].round().clamp(0.0, 255.0) as u8,
                    data[plane * 2 + index].round().clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    image
}
