//! LaMa 512x512 ROI inpainting. Pixel inputs and outputs stay in Rust.

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage, RgbaImage};
use ndarray::Array4;
use ort::session::Session;

const SIZE: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelTransform {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

pub struct LamaInpaint {
    session: Session,
}

impl LamaInpaint {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Ok(Self { session })
    }

    /// Inpaint an arbitrary 32..1024 ROI. The ONNX contract is fixed at 512.
    pub fn infer(&mut self, image: &RgbImage, mask: &GrayImage) -> Result<RgbaImage> {
        anyhow::ensure!(
            image.dimensions() == mask.dimensions(),
            "LaMa image/mask dimensions differ"
        );
        anyhow::ensure!(image.width() > 0 && image.height() > 0, "empty LaMa ROI");
        anyhow::ensure!(mask.pixels().any(|pixel| pixel[0] > 0), "empty LaMa mask");

        let (model_image, model_mask, transform) = prepare_model_inputs(image, mask);
        let (image_input, mask_input) = build_inputs(&model_image, &model_mask);
        let image_value = ort::value::Value::from_array(image_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let mask_value = ort::value::Value::from_array(mask_input)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["image" => image_value, "mask" => mask_value])
            .map_err(|error| anyhow::anyhow!("LaMa run: {error:?}"))?;
        let (_, output) = outputs.iter().next().context("LaMa model has no output")?;
        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let dimensions: Vec<usize> = shape.iter().map(|value| *value as usize).collect();
        anyhow::ensure!(
            dimensions == [1, 3, SIZE as usize, SIZE as usize],
            "unexpected LaMa output {dimensions:?}"
        );
        let prediction_512 = output_to_rgb(data);
        let prediction =
            restore_prediction(&prediction_512, image.width(), image.height(), transform);
        Ok(compose_patch(image, &prediction, mask))
    }

    /// Adaptive connected-component full-image inpainting:
    /// 1. Dilates the input mask by `dilate_px` (to cover soft edges & cast shadows) and
    ///    optionally subtracts `protect_mask` (e.g., hero portrait subjects).
    /// 2. Splits distant disconnected masked objects into separate local ROIs so each
    ///    object/passerby receives full 512x512 LaMa resolution instead of being shrunk.
    /// 3. Expands each ROI by ~2.0x context (minimum 256px window) for natural background
    ///    continuation, composites with inward-only feathered alpha, and leaves every pixel
    ///    outside the mask untouched at original resolution.
    pub fn inpaint_adaptive(
        &mut self,
        full_image: &RgbImage,
        full_mask: &GrayImage,
        protect_mask: Option<&GrayImage>,
        dilate_px: u32,
    ) -> Result<Vec<AdaptivePatch>> {
        let (fw, fh) = full_image.dimensions();
        anyhow::ensure!(full_mask.dimensions() == (fw, fh), "mask size mismatch");
        if let Some(pm) = protect_mask {
            anyhow::ensure!(pm.dimensions() == (fw, fh), "protect_mask size mismatch");
        }
        let mut work_mask = if dilate_px > 0 {
            dilate_mask(full_mask, dilate_px)
        } else {
            full_mask.clone()
        };
        if let Some(pm) = protect_mask {
            for y in 0..fh {
                for x in 0..fw {
                    if pm.get_pixel(x, y)[0] > 127 {
                        work_mask.put_pixel(x, y, image::Luma([0]));
                    }
                }
            }
        }
        let components = extract_mask_components(&work_mask, 16);
        if components.is_empty() {
            return Ok(Vec::new());
        }

        let mut working_rgb = full_image.clone();
        let mut patches = Vec::with_capacity(components.len());
        for comp_box in components {
            let [bx0, by0, bx1, by1] = comp_box;
            let bw = (bx1 - bx0).max(1);
            let bh = (by1 - by0).max(1);
            let ctx_w = ((bw as f32 * 2.1).round() as u32).max(256).min(fw);
            let ctx_h = ((bh as f32 * 2.1).round() as u32).max(256).min(fh);
            // Keep context aspect ratio sane (at most 2.2:1) so LaMa 512 letterbox stays sharp
            let ctx_w = ctx_w.max((ctx_h as f32 / 2.2) as u32).min(fw);
            let ctx_h = ctx_h.max((ctx_w as f32 / 2.2) as u32).min(fh);

            let cx = (bx0 + bx1) / 2;
            let cy = (by0 + by1) / 2;
            let mut rx0 = cx.saturating_sub(ctx_w / 2);
            let mut ry0 = cy.saturating_sub(ctx_h / 2);
            if rx0 + ctx_w > fw {
                rx0 = fw.saturating_sub(ctx_w);
            }
            if ry0 + ctx_h > fh {
                ry0 = fh.saturating_sub(ctx_h);
            }
            let rw = ctx_w.min(fw - rx0);
            let rh = ctx_h.min(fh - ry0);

            let roi_img = image::imageops::crop_imm(&working_rgb, rx0, ry0, rw, rh).to_image();
            // Build local mask restricted to this component's bbox (so nearby unrelated objects stay intact)
            let mut roi_mask = GrayImage::new(rw, rh);
            let mut has_fg = false;
            for y in by0.max(ry0)..by1.min(ry0 + rh) {
                for x in bx0.max(rx0)..bx1.min(rx0 + rw) {
                    if work_mask.get_pixel(x, y)[0] > 127 {
                        roi_mask.put_pixel(x - rx0, y - ry0, image::Luma([255]));
                        has_fg = true;
                    }
                }
            }
            if !has_fg {
                continue;
            }

            let patch_rgba = self.infer(&roi_img, &roi_mask)?;

            // Blend into `working_rgb` so subsequent overlapping ROIs see already-erased background
            for y in 0..rh {
                for x in 0..rw {
                    let p = patch_rgba.get_pixel(x, y).0;
                    if p[3] == 0 {
                        continue;
                    }
                    let a = p[3] as f32 / 255.0;
                    let dst = working_rgb.get_pixel_mut(rx0 + x, ry0 + y).0;
                    let blended = [
                        (dst[0] as f32 * (1.0 - a) + p[0] as f32 * a).round().clamp(0.0, 255.0) as u8,
                        (dst[1] as f32 * (1.0 - a) + p[1] as f32 * a).round().clamp(0.0, 255.0) as u8,
                        (dst[2] as f32 * (1.0 - a) + p[2] as f32 * a).round().clamp(0.0, 255.0) as u8,
                    ];
                    *working_rgb.get_pixel_mut(rx0 + x, ry0 + y) = image::Rgb(blended);
                }
            }

            // Trim output patch tightly to the non-zero alpha bounding box (saves RAM & speeds compositing)
            let px0 = bx0.max(rx0) - rx0;
            let py0 = by0.max(ry0) - ry0;
            let px1 = bx1.min(rx0 + rw) - rx0;
            let py1 = by1.min(ry0 + rh) - ry0;
            let tw = (px1 - px0).max(1);
            let th = (py1 - py0).max(1);
            let tight = image::imageops::crop_imm(&patch_rgba, px0, py0, tw, th).to_image();
            patches.push(AdaptivePatch {
                rect_norm: [
                    (rx0 + px0) as f32 / fw as f32,
                    (ry0 + py0) as f32 / fh as f32,
                    (rx0 + px0 + tw) as f32 / fw as f32,
                    (ry0 + py0 + th) as f32 / fh as f32,
                ],
                rgba: tight,
            });
        }
        Ok(patches)
    }
}

/// One tight feathered RGBA patch produced by `LamaInpaint::inpaint_adaptive`.
#[derive(Debug, Clone)]
pub struct AdaptivePatch {
    pub rect_norm: [f32; 4],
    pub rgba: RgbaImage,
}

/// Separable fast disk-like morphological dilation on a binary mask.
pub fn dilate_mask(mask: &GrayImage, radius: u32) -> GrayImage {
    if radius == 0 {
        return mask.clone();
    }
    let (w, h) = mask.dimensions();
    let r = radius as i32;
    let mut horiz = GrayImage::new(w, h);
    for y in 0..h {
        let mut last_fg = -100_000i32;
        for x in 0..w as i32 {
            if mask.get_pixel(x as u32, y)[0] > 127 {
                last_fg = x;
            }
            if x - last_fg <= r {
                horiz.put_pixel(x as u32, y, image::Luma([255]));
            }
        }
        last_fg = 100_000_000i32;
        for x in (0..w as i32).rev() {
            if mask.get_pixel(x as u32, y)[0] > 127 {
                last_fg = x;
            }
            if last_fg - x <= r {
                horiz.put_pixel(x as u32, y, image::Luma([255]));
            }
        }
    }
    let mut out = GrayImage::new(w, h);
    for x in 0..w {
        let mut last_fg = -100_000i32;
        for y in 0..h as i32 {
            if horiz.get_pixel(x, y as u32)[0] > 127 {
                last_fg = y;
            }
            if y - last_fg <= r {
                out.put_pixel(x, y as u32, image::Luma([255]));
            }
        }
        last_fg = 100_000_000i32;
        for y in (0..h as i32).rev() {
            if horiz.get_pixel(x, y as u32)[0] > 127 {
                last_fg = y;
            }
            if last_fg - y <= r {
                out.put_pixel(x, y as u32, image::Luma([255]));
            }
        }
    }
    out
}

/// Extract connected-component bounding boxes `[x0, y0, x1, y1]` (on a 4x downscaled grid for speed)
/// and merge boxes that are very close together (`merge_gap` px).
fn extract_mask_components(mask: &GrayImage, min_pixels: u32) -> Vec<[u32; 4]> {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let stride = (w.max(h) / 256).clamp(1, 8);
    let gw = (w + stride - 1) / stride;
    let gh = (h + stride - 1) / stride;
    let mut grid = vec![0u8; (gw * gh) as usize];
    for y in 0..h {
        let gy = y / stride;
        for x in 0..w {
            if mask.get_pixel(x, y)[0] > 127 {
                grid[(gy * gw + x / stride) as usize] = 1;
            }
        }
    }
    let mut visited = vec![false; (gw * gh) as usize];
    let mut boxes: Vec<[u32; 4]> = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    for sy in 0..gh {
        for sx in 0..gw {
            let si = (sy * gw + sx) as usize;
            if grid[si] == 0 || visited[si] {
                continue;
            }
            visited[si] = true;
            queue.push_back((sx, sy));
            let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
            let mut cnt = 0u32;
            while let Some((cx, cy)) = queue.pop_front() {
                cnt += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as u32) < gw && (ny as u32) < gh {
                        let ni = (ny as u32 * gw + nx as u32) as usize;
                        if grid[ni] != 0 && !visited[ni] {
                            visited[ni] = true;
                            queue.push_back((nx as u32, ny as u32));
                        }
                    }
                }
            }
            if cnt * stride * stride >= min_pixels {
                boxes.push([
                    x0 * stride,
                    y0 * stride,
                    ((x1 + 1) * stride).min(w),
                    ((y1 + 1) * stride).min(h),
                ]);
            }
        }
    }
    // Merge nearby boxes within 24px gap so fragmented mask pieces stay coherent
    let gap = 24u32;
    let mut merged = true;
    while merged {
        merged = false;
        'outer: for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let a = boxes[i];
                let b = boxes[j];
                let overlap_x = a[0] <= b[2].saturating_add(gap) && b[0] <= a[2].saturating_add(gap);
                let overlap_y = a[1] <= b[3].saturating_add(gap) && b[1] <= a[3].saturating_add(gap);
                if overlap_x && overlap_y {
                    boxes[i] = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                    boxes.remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
    }
    boxes
}

impl crate::tensor_boundary::PreparedModelExecutor for LamaInpaint {
    fn model(&self) -> pm_render_contract::TensorModel {
        pm_render_contract::TensorModel::Lama
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<pm_render_contract::SealedTensorBundle> {
        crate::tensor_boundary::execute_lama_session(&mut self.session, prepared)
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

/// Preserve ROI geometry inside the square model input. RGB padding repeats
/// the nearest edge pixel while the mask padding remains zero.
fn prepare_model_inputs(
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
    let mut resized_mask = image::imageops::resize(
        mask,
        transform.width,
        transform.height,
        image::imageops::FilterType::Nearest,
    );
    if !resized_mask.pixels().any(|pixel| pixel[0] > 127) {
        if let Some((source_x, source_y, _)) = mask.enumerate_pixels().find(|(_, _, p)| p[0] > 0) {
            let target_x = ((source_x as u64 * transform.width as u64) / image.width() as u64)
                .min(transform.width as u64 - 1) as u32;
            let target_y = ((source_y as u64 * transform.height as u64) / image.height() as u64)
                .min(transform.height as u64 - 1) as u32;
            resized_mask.put_pixel(target_x, target_y, image::Luma([255]));
        }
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
    let mut model_mask = GrayImage::from_pixel(SIZE, SIZE, image::Luma([0]));
    image::imageops::replace(
        &mut model_mask,
        &resized_mask,
        transform.x as i64,
        transform.y as i64,
    );
    (model_image, model_mask, transform)
}

fn restore_prediction(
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

fn build_inputs(image: &RgbImage, mask: &GrayImage) -> (Array4<f32>, Array4<f32>) {
    let mut image_input = Array4::<f32>::zeros((1, 3, SIZE as usize, SIZE as usize));
    let mut mask_input = Array4::<f32>::zeros((1, 1, SIZE as usize, SIZE as usize));
    for y in 0..SIZE {
        for x in 0..SIZE {
            let pixel = image.get_pixel(x, y).0;
            for channel in 0..3 {
                image_input[[0, channel, y as usize, x as usize]] = pixel[channel] as f32 / 255.0;
            }
            mask_input[[0, 0, y as usize, x as usize]] = if mask.get_pixel(x, y)[0] > 127 {
                1.0
            } else {
                0.0
            };
        }
    }
    (image_input, mask_input)
}

fn output_to_rgb(data: &[f32]) -> RgbImage {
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

/// Return model RGB with an inward-only feathered alpha. Outside the exact
/// user mask, RGB is copied from the source and alpha is zero.
pub fn compose_patch(original: &RgbImage, prediction: &RgbImage, mask: &GrayImage) -> RgbaImage {
    assert_eq!(original.dimensions(), prediction.dimensions());
    assert_eq!(original.dimensions(), mask.dimensions());
    let shortest = original.width().min(original.height()).max(1);
    let feather = ((shortest as f32 / 128.0) * 4.0).round().clamp(3.0, 8.0);
    let blurred = image::imageops::blur(mask, feather / 2.2);
    let mut output = RgbaImage::new(original.width(), original.height());
    for y in 0..original.height() {
        for x in 0..original.width() {
            let source = original.get_pixel(x, y).0;
            if mask.get_pixel(x, y)[0] == 0 {
                output.put_pixel(x, y, image::Rgba([source[0], source[1], source[2], 0]));
                continue;
            }
            let alpha = blurred.get_pixel(x, y)[0].max(1);
            let predicted = prediction.get_pixel(x, y).0;
            output.put_pixel(
                x,
                y,
                image::Rgba([predicted[0], predicted[1], predicted[2], alpha]),
            );
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocessing_uses_rgb_zero_to_one_and_binary_mask() {
        let image = RgbImage::from_pixel(SIZE, SIZE, image::Rgb([255, 128, 0]));
        let mut mask = GrayImage::from_pixel(SIZE, SIZE, image::Luma([0]));
        mask.put_pixel(10, 10, image::Luma([255]));
        let (image_input, mask_input) = build_inputs(&image, &mask);
        assert_eq!(image_input[[0, 0, 0, 0]], 1.0);
        assert!((image_input[[0, 1, 0, 0]] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(image_input[[0, 2, 0, 0]], 0.0);
        assert_eq!(mask_input[[0, 0, 0, 0]], 0.0);
        assert_eq!(mask_input[[0, 0, 10, 10]], 1.0);
    }

    #[test]
    fn output_is_clamped_from_planar_zero_to_255() {
        let plane = (SIZE * SIZE) as usize;
        let mut data = vec![0.0f32; plane * 3];
        data[0] = -20.0;
        data[plane] = 128.4;
        data[plane * 2] = 300.0;
        assert_eq!(output_to_rgb(&data).get_pixel(0, 0).0, [0, 128, 255]);
    }

    #[test]
    fn non_square_inputs_are_letterboxed_without_mask_padding() {
        let image = RgbImage::from_fn(320, 80, |x, y| {
            image::Rgb([(x % 255) as u8, (y % 255) as u8, 90])
        });
        let mut mask = GrayImage::from_pixel(320, 80, image::Luma([0]));
        mask.put_pixel(160, 40, image::Luma([255]));
        let (model_image, model_mask, transform) = prepare_model_inputs(&image, &mask);
        assert_eq!(
            transform,
            ModelTransform {
                x: 0,
                y: 192,
                width: 512,
                height: 128
            }
        );
        assert_eq!(model_mask.get_pixel(256, 64)[0], 0);
        assert_eq!(model_mask.get_pixel(256, 256)[0], 255);
        assert_eq!(
            model_image.get_pixel(256, 0),
            model_image.get_pixel(256, 192)
        );
        assert_eq!(
            model_image.get_pixel(256, 511),
            model_image.get_pixel(256, 319)
        );

        let restored = restore_prediction(&model_image, image.width(), image.height(), transform);
        assert_eq!(restored.dimensions(), image.dimensions());
    }

    #[test]
    fn very_thin_mask_survives_downscaling() {
        let image = RgbImage::from_pixel(1024, 32, image::Rgb([80, 90, 100]));
        let mut mask = GrayImage::from_pixel(1024, 32, image::Luma([0]));
        mask.put_pixel(1023, 31, image::Luma([255]));
        let (_, model_mask, transform) = prepare_model_inputs(&image, &mask);
        assert_eq!(transform.width, 512);
        assert_eq!(transform.height, 16);
        assert!(model_mask.pixels().any(|pixel| pixel[0] == 255));
    }

    #[test]
    fn feather_never_changes_pixels_outside_original_mask() {
        let original = RgbImage::from_pixel(64, 64, image::Rgb([20, 40, 60]));
        let prediction = RgbImage::from_pixel(64, 64, image::Rgb([200, 180, 160]));
        let mut mask = GrayImage::from_pixel(64, 64, image::Luma([0]));
        for y in 16..48 {
            for x in 16..48 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let patch = compose_patch(&original, &prediction, &mask);
        assert_eq!(patch.get_pixel(8, 8).0, [20, 40, 60, 0]);
        assert_eq!(&patch.get_pixel(32, 32).0[..3], &[200, 180, 160]);
        assert_eq!(patch.get_pixel(32, 32)[3], 255);
        assert!(patch.get_pixel(16, 32)[3] > 0 && patch.get_pixel(16, 32)[3] < 255);
        for y in 0..64 {
            for x in 0..64 {
                if mask.get_pixel(x, y)[0] == 0 {
                    assert_eq!(patch.get_pixel(x, y).0, [20, 40, 60, 0]);
                }
            }
        }
    }
}
