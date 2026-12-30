//! Offline Spatial AI Color Matching (`ai_color_match.onnx`).
//!
//! Model contract (`ai-color-match-v1`):
//! - Inputs:  `source`    FP32 `[1, 3, 256, 256]` display sRGB `[0, 1]`
//!            `reference` FP32 `[1, 3, 256, 256]` display sRGB `[0, 1]`
//! - Outputs: `delta_lut`      FP32 `[1, 17, 17, 17, 3]` (R-fastest `[b, g, r, 3]`)
//!            `bilateral_grid` FP32 `[1, 8, 16, 16, 12]` (`[d_luma, y, x, 12]`)

use std::{
    collections::hash_map::DefaultHasher,
    hash::{Hash, Hasher},
    path::Path,
};

use anyhow::{ensure, Context, Result};
use half::f16;
use ndarray::Array4;
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::{TensorElementType, ValueType},
};
use pm_engine::{color_match::AiColorMatchData, DecodedImage, SourceEncoding};

pub const MODEL_FILENAME: &str = "ai_color_match.onnx";
pub const INPUT_SIZE: usize = 256;

pub struct AiColorMatcher {
    session: Session,
}

impl AiColorMatcher {
    pub fn new(model_path: &str) -> Result<Self> {
        let path = Path::new(model_path);
        ensure!(
            path.file_name().and_then(|s| s.to_str()) == Some(MODEL_FILENAME),
            "ai_color_match requires {MODEL_FILENAME}"
        );
        ensure!(path.is_file(), "ai_color_match model missing: {model_path}");
        crate::session::ensure_ort_dylib()?;
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, 6);
        let session = Session::builder()?
            .with_no_environment_execution_providers()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_file(path)
            .with_context(|| format!("load ai_color_match ONNX {model_path}"))?;
        Self::from_session(session)
    }

    fn from_session(session: Session) -> Result<Self> {
        ensure!(
            session.inputs().len() == 2 && session.outputs().len() == 2,
            "ai_color_match expects 2 inputs and 2 outputs"
        );
        let check_shape = |outlet: &ort::value::Outlet, name: &str, expected: &[i64]| -> Result<()> {
            ensure!(
                outlet.name() == name,
                "ai_color_match tensor name mismatch: expected {name}, got {}",
                outlet.name()
            );
            ensure!(
                matches!(
                    outlet.dtype(),
                    ValueType::Tensor { ty, shape, .. }
                        if *ty == TensorElementType::Float32
                            && shape.iter().copied().eq(expected.iter().copied())
                ),
                "ai_color_match {name} must be FP32 {expected:?}"
            );
            Ok(())
        };
        check_shape(&session.inputs()[0], "source", &[1, 3, 256, 256])?;
        check_shape(&session.inputs()[1], "reference", &[1, 3, 256, 256])?;
        check_shape(&session.outputs()[0], "delta_lut", &[1, 17, 17, 17, 3])?;
        check_shape(&session.outputs()[1], "bilateral_grid", &[1, 8, 16, 16, 12])?;
        Ok(Self { session })
    }

    /// Predict spatial `17^3` LUT + `8x16x16x12` bilateral affine grid from decoded source + ref path.
    pub fn match_decoded_and_file(
        &mut self,
        decoded: &DecodedImage,
        ref_path: &Path,
    ) -> Result<AiColorMatchData> {
        let src = decoded_to_srgb_256_nchw(decoded)?;
        let ref_arr = load_file_to_srgb_256_nchw(ref_path)?;
        self.run_tensors(&src, &ref_arr)
    }

    /// Predict directly from two `[1, 3, 256, 256]` FP32 sRGB `[0, 1]` arrays.
    pub fn run_tensors(
        &mut self,
        source: &Array4<f32>,
        reference: &Array4<f32>,
    ) -> Result<AiColorMatchData> {
        let src_val = ort::value::Value::from_array(source.clone())
            .map_err(|e| anyhow::anyhow!("ai_color_match source tensor: {e:?}"))?;
        let ref_val = ort::value::Value::from_array(reference.clone())
            .map_err(|e| anyhow::anyhow!("ai_color_match ref tensor: {e:?}"))?;

        let (delta_lut, bilateral_grid) = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["source" => src_val, "reference" => ref_val],
            |e| anyhow::anyhow!("ai_color_match inference: {e:?}"),
            |outputs| {
                let lut_val = outputs
                    .get("delta_lut")
                    .context("ai_color_match missing 'delta_lut' output")?;
                let (lut_shape, lut_data) = lut_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("ai_color_match extract delta_lut: {e:?}"))?;
                ensure!(
                    lut_shape.iter().copied().eq([1, 17, 17, 17, 3]),
                    "unexpected delta_lut shape: {lut_shape:?}"
                );
                let grid_val = outputs
                    .get("bilateral_grid")
                    .context("ai_color_match missing 'bilateral_grid' output")?;
                let (grid_shape, grid_data) = grid_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("ai_color_match extract bilateral_grid: {e:?}"))?;
                ensure!(
                    grid_shape.iter().copied().eq([1, 8, 16, 16, 12]),
                    "unexpected bilateral_grid shape: {grid_shape:?}"
                );
                Ok((lut_data.to_vec(), grid_data.to_vec()))
            },
        )?;

        let mut h = DefaultHasher::new();
        for v in delta_lut.iter().chain(bilateral_grid.iter()) {
            v.to_bits().hash(&mut h);
        }
        AiColorMatchData::from_raw_outputs(&delta_lut, &bilateral_grid, h.finish())
    }
}

#[inline]
fn linear_to_srgb_ch(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert decoded engine RGBA-f16 image to `[1, 3, 256, 256]` display sRGB `[0, 1]` matching S5 shoulder.
pub fn decoded_to_srgb_256_nchw(decoded: &DecodedImage) -> Result<Array4<f32>> {
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    ensure!(w > 0 && h > 0, "empty decoded image");
    let expected = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(8))
        .context("decoded buffer overflow")?;
    ensure!(decoded.pixels_f16.len() >= expected, "decoded pixels_f16 shorter than dimensions");

    let is_linear = decoded.encoding == SourceEncoding::LinearSrgb;
    let source_y = (-(0.7 - decoded.exif.exposure_bias.clamp(-5.0, 5.0))).exp2();
    let denom_y = (source_y + 0.000244140625_f32).max(1.0 / 65536.0);

    let mut out = Array4::<f32>::zeros((1, 3, INPUT_SIZE, INPUT_SIZE));
    for dy in 0..INPUT_SIZE {
        let y0 = (dy * h) / INPUT_SIZE;
        let y1 = (((dy + 1) * h) / INPUT_SIZE).max(y0 + 1).min(h);
        for dx in 0..INPUT_SIZE {
            let x0 = (dx * w) / INPUT_SIZE;
            let x1 = (((dx + 1) * w) / INPUT_SIZE).max(x0 + 1).min(w);
            let mut acc = [0.0_f32; 3];
            let mut cnt = 0usize;
            for sy in y0..y1 {
                let row = sy * w * 8;
                for sx in x0..x1 {
                    let off = row + sx * 8;
                    let r = f16::from_le_bytes([decoded.pixels_f16[off], decoded.pixels_f16[off + 1]]).to_f32();
                    let g = f16::from_le_bytes([decoded.pixels_f16[off + 2], decoded.pixels_f16[off + 3]]).to_f32();
                    let b = f16::from_le_bytes([decoded.pixels_f16[off + 4], decoded.pixels_f16[off + 5]]).to_f32();
                    let srgb = if is_linear {
                        let clean = [r.max(0.0), g.max(0.0), b.max(0.0)];
                        let y_lin = 0.30 * clean[0] + 0.59 * clean[1] + 0.11 * clean[2];
                        let scene = (y_lin + 0.000244140625_f32) / denom_y;
                        let film = (0.0014263709_f32 + scene).powf(1.5);
                        let mapped_y = (film / (0.35435542_f32 + film)).clamp(0.0, 1.0);
                        let lin = if y_lin > 1.0 / 65536.0 {
                            let scale = mapped_y / y_lin;
                            [
                                (clean[0] * scale).clamp(0.0, 1.0),
                                (clean[1] * scale).clamp(0.0, 1.0),
                                (clean[2] * scale).clamp(0.0, 1.0),
                            ]
                        } else {
                            [mapped_y, mapped_y, mapped_y]
                        };
                        [
                            linear_to_srgb_ch(lin[0]),
                            linear_to_srgb_ch(lin[1]),
                            linear_to_srgb_ch(lin[2]),
                        ]
                    } else {
                        [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
                    };
                    acc[0] += srgb[0];
                    acc[1] += srgb[1];
                    acc[2] += srgb[2];
                    cnt += 1;
                }
            }
            let inv = 1.0 / cnt.max(1) as f32;
            out[[0, 0, dy, dx]] = acc[0] * inv;
            out[[0, 1, dy, dx]] = acc[1] * inv;
            out[[0, 2, dy, dx]] = acc[2] * inv;
        }
    }
    Ok(out)
}

/// Load any image file (JPEG/PNG/TIFF/WebP/RAW) into `[1, 3, 256, 256]` upright display sRGB `[0, 1]`.
pub fn load_file_to_srgb_256_nchw(path: &Path) -> Result<Array4<f32>> {
    if let Ok(bytes) = std::fs::read(path) {
        let orientation = pm_engine::read_source_orientation(&mut std::io::Cursor::new(&bytes));
        if let Ok(reader) = image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format() {
            if let Ok(mut img) = reader.decode() {
                if orientation != 1 {
                    if let Some(ori) =
                        image::metadata::Orientation::from_exif(orientation.min(u8::MAX as u16) as u8)
                    {
                        img.apply_orientation(ori);
                    }
                }
                let rgb = image::imageops::resize(
                    &img.to_rgb8(),
                    INPUT_SIZE as u32,
                    INPUT_SIZE as u32,
                    image::imageops::FilterType::Triangle,
                );
                let mut out = Array4::<f32>::zeros((1, 3, INPUT_SIZE, INPUT_SIZE));
                for y in 0..INPUT_SIZE {
                    for x in 0..INPUT_SIZE {
                        let p = rgb.get_pixel(x as u32, y as u32).0;
                        out[[0, 0, y, x]] = p[0] as f32 / 255.0;
                        out[[0, 1, y, x]] = p[1] as f32 / 255.0;
                        out[[0, 2, y, x]] = p[2] as f32 / 255.0;
                    }
                }
                return Ok(out);
            }
        }
    }
    let decoded = pm_engine::decode::decode_file(path)
        .with_context(|| format!("decode reference image {}", path.display()))?;
    decoded_to_srgb_256_nchw(&decoded)
}
