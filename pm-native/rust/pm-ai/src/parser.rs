//! Self-trained FaceParsing-SegNeXt, 22 classes on CelebAMask-HQ extensions.
//! Per-face high-resolution square crop -> 512x512 -> ten soft semantic planes.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

pub const SOFT_FACE_SKIN: usize = 0;
pub const SOFT_NECK: usize = 1;
pub const SOFT_BROWS: usize = 2;
pub const SOFT_EYES: usize = 3;
pub const SOFT_LIPS: usize = 4;
pub const SOFT_MOUTH: usize = 5;
pub const SOFT_ALL_FACE: usize = 6;
pub const SOFT_TEETH: usize = 7;
pub const SOFT_EYE_WHITE: usize = 8;
pub const SOFT_IRIS: usize = 9;
pub const SOFT_HAIR: usize = 10;
pub const SOFT_PARTS: usize = 11;

const SIZE: u32 = 512;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];
const CLASSES: usize = 22;
const CLS_SKIN: usize = 1;
const CLS_NOSE: usize = 2;
const CLS_EYE_WHITE_L: usize = 4;
const CLS_EYE_WHITE_R: usize = 5;
const CLS_BROW_L: usize = 6;
const CLS_BROW_R: usize = 7;
const CLS_EAR_L: usize = 8;
const CLS_EAR_R: usize = 9;
const CLS_MOUTH: usize = 10;
const CLS_LIP_U: usize = 11;
const CLS_LIP_L: usize = 12;
const CLS_HAIR: usize = 13;
const CLS_NECK: usize = 17;
const CLS_IRIS_L: usize = 19;
const CLS_IRIS_R: usize = 20;
const CLS_TEETH: usize = 21;

pub struct FaceParser {
    session: Session,
}

pub struct FaceMask {
    /// Square crop in analysis-image coordinates: x, y, size.
    pub rect: [u32; 3],
    /// Product semantics plus distinct eye-white and iris planes for auditability.
    pub soft_parts: Vec<[u8; SOFT_PARTS]>,
    pub width: u32,
    pub height: u32,
}

impl FaceParser {
    pub(crate) fn from_session(session: Session) -> Self { Self { session } }

    pub(crate) fn session(&self) -> &Session { &self.session }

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

    pub fn parse(&mut self, img: &image::RgbImage, bbox: &[f32; 4]) -> Result<FaceMask> {
        let prepare = crate::portrait_trace::timer();
        let (iw, ih) = img.dimensions();
        let side = (((bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) * 1.6).round() as u32)
            .max(8)
            .min(iw)
            .min(ih);
        let cx = (bbox[0] + bbox[2]) * 0.5;
        let cy = (bbox[1] + bbox[3]) * 0.5;
        let x0 = (cx - side as f32 * 0.5)
            .round()
            .clamp(0.0, (iw - side) as f32) as u32;
        let y0 = (cy - side as f32 * 0.5)
            .round()
            .clamp(0.0, (ih - side) as f32) as u32;
        let crop = image::imageops::crop_imm(img, x0, y0, side, side).to_image();
        let resized =
            image::imageops::resize(&crop, SIZE, SIZE, image::imageops::FilterType::Triangle);
        let mut input = Array4::<f32>::zeros((1, 3, SIZE as usize, SIZE as usize));
        for y in 0..SIZE {
            for x in 0..SIZE {
                let pixel = resized.get_pixel(x, y).0;
                for channel in 0..3 {
                    input[[0, channel, y as usize, x as usize]] =
                        (pixel[channel] as f32 - MEAN[channel]) / STD[channel];
                }
            }
        }
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let prepare_ms = crate::portrait_trace::ms(prepare);
        let (dims, data) = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![value],
            |e| anyhow::anyhow!("segnext22 run: {e:?}"),
            |outputs| {
                let (_, value) = outputs.iter().next().context("segnext22 has no output")?;
                let (shape, data) = value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let dims: Vec<usize> = shape.iter().map(|dim| *dim as usize).collect();
                anyhow::ensure!(
                    dims.len() == 4 && dims[0] == 1 && dims[1] == CLASSES
                        && !data.is_empty()
                        && dims.iter().copied().try_fold(1usize, usize::checked_mul) == Some(data.len()),
                    "unexpected segnext22 output {dims:?}"
                );
                anyhow::ensure!(data.iter().all(|v| v.is_finite()), "non-finite segnext22 output");
                Ok((dims, data.to_vec()))
            },
        )?;
        let postprocess = crate::portrait_trace::timer();
        let (height, width) = (dims[2], dims[3]);
        let plane = width * height;
        let mut soft_parts = vec![[0u8; SOFT_PARTS]; plane];
        for pixel in 0..plane {
            let maximum = (0..CLASSES)
                .map(|class| data[class * plane + pixel])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut probabilities = [0.0f32; CLASSES];
            let mut denominator = 0.0f32;
            for class in 0..CLASSES {
                let probability = (data[class * plane + pixel] - maximum).exp();
                probabilities[class] = probability;
                denominator += probability;
            }
            let sum = |classes: &[usize]| {
                classes
                    .iter()
                    .map(|class| probabilities[*class])
                    .sum::<f32>()
                    / denominator.max(f32::MIN_POSITIVE)
            };
            let values = [
                sum(&[CLS_SKIN, CLS_NOSE, CLS_EAR_L, CLS_EAR_R]),
                sum(&[CLS_NECK]),
                sum(&[CLS_BROW_L, CLS_BROW_R]),
                sum(&[CLS_EYE_WHITE_L, CLS_EYE_WHITE_R, CLS_IRIS_L, CLS_IRIS_R]),
                sum(&[CLS_LIP_U, CLS_LIP_L]),
                sum(&[CLS_MOUTH]),
                sum(&[
                    CLS_SKIN,
                    CLS_NOSE,
                    CLS_EYE_WHITE_L,
                    CLS_EYE_WHITE_R,
                    CLS_BROW_L,
                    CLS_BROW_R,
                    CLS_EAR_L,
                    CLS_EAR_R,
                    CLS_MOUTH,
                    CLS_LIP_U,
                    CLS_LIP_L,
                    CLS_IRIS_L,
                    CLS_IRIS_R,
                    CLS_TEETH,
                ]),
                sum(&[CLS_TEETH]),
                sum(&[CLS_EYE_WHITE_L, CLS_EYE_WHITE_R]),
                sum(&[CLS_IRIS_L, CLS_IRIS_R]),
                sum(&[CLS_HAIR]),
            ];
            for (part, value) in values.into_iter().enumerate() {
                soft_parts[pixel][part] = (value * 255.0).round() as u8;
            }
        }
        crate::portrait_trace::event("face_phases", || serde_json::json!({
            "rect":[x0, y0, side], "prepare_ms":prepare_ms,
            "soft_parts_ms":crate::portrait_trace::ms(postprocess),
        }));
        Ok(FaceMask {
            rect: [x0, y0, side],
            soft_parts,
            width: width as u32,
            height: height as u32,
        })
    }
}

mod executor;
