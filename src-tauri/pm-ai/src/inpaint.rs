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
        let session = Session::builder()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .with_intra_threads(4)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .commit_from_file(model_path)
            .map_err(|error| anyhow::anyhow!("load LaMa model {model_path}: {error:?}"))?;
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
