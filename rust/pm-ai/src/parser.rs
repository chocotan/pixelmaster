//! Face parsing with 22 primary classes and four optional independent overlays.
//! Both model versions produce the same thirteen soft semantic planes.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

use crate::anatomy::face_parse22::{self, FaceParseClass};

pub const SOFT_FACE_SKIN: usize = 0;
pub const SOFT_NECK: usize = 1;
pub const SOFT_BROWS: usize = 2;
pub const SOFT_EYES: usize = 3;
pub const SOFT_LIPS: usize = 4;
/// Face-22 class 10 is the inner mouth, not the aggregate local-tone Mouth.
pub const SOFT_ORAL_CAVITY: usize = 5;
pub const SOFT_MOUTH: usize = SOFT_ORAL_CAVITY;
pub const SOFT_ALL_FACE: usize = 6;
pub const SOFT_TEETH: usize = 7;
pub const SOFT_EYE_WHITE: usize = 8;
pub const SOFT_IRIS: usize = 9;
pub const SOFT_HAIR: usize = 10;
/// Hard head-wear (`FaceParseClass::Hat`); folded into the clothes channel so warps never drag it.
pub const SOFT_HAT: usize = 11;
pub const SOFT_EYE_GLASSES: usize = 12;
/// Neck jewelry (`FaceParseClass::Necklace`); excluded from `NeckSkin` so neck retouch never smears chains/pendants.
pub const SOFT_NECKLACE: usize = 13;
/// Collar/upper garment inside the face crop (`FaceParseClass::Cloth`); folded into `Clothes`.
pub const SOFT_CLOTH: usize = 14;
pub const SOFT_PARTS: usize = 15;

const SIZE: u32 = 512;
const FACE_CROP_SCALE: f32 = 1.6;
const FACE_CROP_MIN_SIDE: u32 = 8;
const OUTPUT_RANK: usize = 4;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];
const CLASSES: usize = face_parse22::NUM_CLASSES;
pub const AUX_EYELASH: usize = 0;
pub const AUX_NOSTRIL: usize = 1;
pub const AUX_BEARD: usize = 2;
pub const AUX_OTHER_SKIN: usize = 3;
pub const AUX_PARTS: usize = 4;
const CLASSES_WITH_AUX: usize = CLASSES + AUX_PARTS;

pub struct FaceParser {
    session: Session,
}

pub struct FaceMask {
    /// Square crop in analysis-image coordinates: x, y, size.
    pub rect: [u32; 3],
    /// Product semantics plus distinct eye-white and iris planes for auditability.
    pub soft_parts: Vec<[u8; SOFT_PARTS]>,
    /// Optional per-pixel eyelash, nostril, beard and other-skin probabilities on the same grid.
    pub aux_parts: Option<Vec<[u8; AUX_PARTS]>>,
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
        let side = (((bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) * FACE_CROP_SCALE).round() as u32)
            .max(FACE_CROP_MIN_SIDE)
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
            |e| anyhow::anyhow!("face parser run: {e:?}"),
            |outputs| {
                let (_, value) = outputs.iter().next().context("face parser has no output")?;
                let (shape, data) = value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let dims: Vec<usize> = shape.iter().map(|dim| *dim as usize).collect();
                anyhow::ensure!(
                    dims.len() == OUTPUT_RANK && dims[0] == 1
                        && matches!(dims[1], CLASSES | CLASSES_WITH_AUX)
                        && !data.is_empty()
                        && dims.iter().copied().try_fold(1usize, usize::checked_mul) == Some(data.len()),
                    "unexpected face parser output {dims:?}"
                );
                anyhow::ensure!(data.iter().all(|v| v.is_finite()), "non-finite face parser output");
                Ok((dims, data.to_vec()))
            },
        )?;
        let postprocess = crate::portrait_trace::timer();
        let (height, width) = (dims[2], dims[3]);
        let (soft_parts, aux_parts) = decode_face_parser_output(&dims, &data)?;
        crate::portrait_trace::event("face_phases", || serde_json::json!({
            "channels":dims[1], "has_aux":aux_parts.is_some(),
            "rect":[x0, y0, side], "prepare_ms":prepare_ms,
            "soft_parts_ms":crate::portrait_trace::ms(postprocess),
        }));
        Ok(FaceMask {
            rect: [x0, y0, side],
            soft_parts,
            aux_parts,
            width: width as u32,
            height: height as u32,
        })
    }
}

fn dilate_max_f32(src: &[f32], width: usize, height: usize, rad: usize) -> Vec<f32> {
    let plane = width * height;
    let mut horiz = vec![0.0f32; plane];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let x0 = x.saturating_sub(rad);
            let x1 = (x + rad).min(width - 1);
            let mut best = 0.0f32;
            for xx in x0..=x1 {
                best = best.max(src[row + xx]);
            }
            horiz[row + x] = best;
        }
    }
    let mut out = vec![0.0f32; plane];
    for y in 0..height {
        let y0 = y.saturating_sub(rad);
        let y1 = (y + rad).min(height - 1);
        let row = y * width;
        for x in 0..width {
            let mut best = 0.0f32;
            for yy in y0..=y1 {
                best = best.max(horiz[yy * width + x]);
            }
            out[row + x] = best;
        }
    }
    out
}

fn decode_face_parser_output(
    dims: &[usize],
    data: &[f32],
) -> Result<(Vec<[u8; SOFT_PARTS]>, Option<Vec<[u8; AUX_PARTS]>>)> {
    anyhow::ensure!(
        dims.len() == OUTPUT_RANK
            && dims[0] == 1
            && matches!(dims[1], CLASSES | CLASSES_WITH_AUX)
            && !data.is_empty()
            && dims.iter().copied().try_fold(1usize, usize::checked_mul) == Some(data.len()),
        "unexpected face parser output {dims:?}"
    );
    let (height, width) = (dims[2], dims[3]);
    let plane = width * height;

    // Overlays can overlap each other and the primary classes. They never enter the softmax.
    let mut p_lash_dil: Option<Vec<f32>> = None;
    let aux_parts = (dims[1] == CLASSES_WITH_AUX).then(|| {
        let mut parts = vec![[0u8; AUX_PARTS]; plane];
        let mut p_lash = vec![0.0f32; plane];
        for (channel, logits) in data[CLASSES * plane..].chunks_exact(plane).enumerate() {
            for (idx, (pixel, &logit)) in parts.iter_mut().zip(logits).enumerate() {
                let q = 1.0 / (1.0 + (-logit).exp());
                pixel[channel] = (q * 255.0).round() as u8;
                if channel == AUX_EYELASH {
                    p_lash[idx] = q;
                }
            }
        }
        if width > 0 && height > 0 && p_lash.iter().any(|&v| v > 1e-4) {
            let rad = (width / 256).clamp(1, 2);
            p_lash_dil = Some(dilate_max_f32(&p_lash, width, height, rad));
        }
        parts
    });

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
        let sum = |classes: &[FaceParseClass]| {
            classes
                .iter()
                .map(|&class| probabilities[class as usize])
                .sum::<f32>()
                / denominator.max(f32::MIN_POSITIVE)
        };
        let mut values = [0.0f32; SOFT_PARTS];
        values[SOFT_FACE_SKIN] = sum(face_parse22::FACE_SKIN_CLASSES);
        if let Some(lash) = p_lash_dil.as_deref() {
            // Exclude dilated 26-ch `AUX_EYELASH` from `SOFT_FACE_SKIN` only, keeping
            // `SOFT_EYE_WHITE`, `SOFT_IRIS`, `SOFT_EYES`, `SOFT_ALL_FACE` and bank ABI untouched.
            values[SOFT_FACE_SKIN] *= 1.0 - (lash[pixel] * 1.35).clamp(0.0, 1.0);
        }
        values[SOFT_NECK] = sum(&[FaceParseClass::Neck]);
        values[SOFT_BROWS] = sum(face_parse22::BROWS_CLASSES);
        values[SOFT_EYES] = sum(face_parse22::EYES_CLASSES);
        values[SOFT_LIPS] = sum(face_parse22::LIPS_CLASSES);
        values[SOFT_ORAL_CAVITY] = sum(&[FaceParseClass::Mouth]);
        values[SOFT_EYE_GLASSES] = sum(&[FaceParseClass::EyeGlasses]);
        values[SOFT_ALL_FACE] = sum(face_parse22::ALL_FACE_CLASSES);
        values[SOFT_TEETH] = sum(&[FaceParseClass::Teeth]);
        values[SOFT_EYE_WHITE] = sum(face_parse22::EYE_WHITE_CLASSES);
        values[SOFT_IRIS] = sum(face_parse22::IRIS_CLASSES);
        values[SOFT_HAIR] = sum(&[FaceParseClass::Hair]);
        values[SOFT_HAT] = sum(&[FaceParseClass::Hat]);
        values[SOFT_NECKLACE] = sum(&[FaceParseClass::Necklace]);
        values[SOFT_CLOTH] = sum(&[FaceParseClass::Cloth]);
        for (part, value) in values.into_iter().enumerate() {
            soft_parts[pixel][part] = (value * 255.0).round() as u8;
        }
    }
    // Dilate thin necklace chains by ~2 px in face-crop space so anti-aliased jewelry edges
    // are cleanly excluded from `NeckSkin` without eroding visible neck skin.
    if soft_parts.iter().any(|p| p[SOFT_NECKLACE] >= 25) && width > 1 && height > 1 {
        let rad = (width / 256).clamp(1, 3);
        let mut horiz = vec![0u8; plane];
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let x0 = x.saturating_sub(rad);
                let x1 = (x + rad).min(width - 1);
                let mut best = 0u8;
                for xx in x0..=x1 {
                    best = best.max(soft_parts[row + xx][SOFT_NECKLACE]);
                }
                horiz[row + x] = best;
            }
        }
        for y in 0..height {
            let y0 = y.saturating_sub(rad);
            let y1 = (y + rad).min(height - 1);
            let row = y * width;
            for x in 0..width {
                let mut best = 0u8;
                for yy in y0..=y1 {
                    best = best.max(horiz[yy * width + x]);
                }
                soft_parts[row + x][SOFT_NECKLACE] = best;
            }
        }
    }
    Ok((soft_parts, aux_parts))
}

mod executor;
mod textured;
pub use textured::TexturedParser;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aux_eyelash_attenuates_face_skin_only_and_preserves_eye_and_all_face_planes() -> Result<()> {
        let (h, w) = (9usize, 9usize);
        let plane = w * h;
        let mut logits_22 = vec![-10.0f32; CLASSES * plane];
        for px in 0..plane {
            logits_22[(FaceParseClass::Skin as usize) * plane + px] = 8.0;
        }
        // Put mixed eye-white + iris + skin semantics on pixel (4, 4) to verify none of them change.
        let center = 4 * w + 4;
        logits_22[(FaceParseClass::Skin as usize) * plane + center] = 1.0;
        logits_22[(FaceParseClass::LeftEyeWhite as usize) * plane + center] = 1.0;
        logits_22[(FaceParseClass::LeftIris as usize) * plane + center] = 1.0;

        let mut logits_26 = vec![-10.0f32; CLASSES_WITH_AUX * plane];
        logits_26[..CLASSES * plane].copy_from_slice(&logits_22);
        // Strong eyelash at (4, 4) -> sigmoid(6.0) ~= 0.9975 -> 1.35x clamps to 1.0 exclusion.
        logits_26[(CLASSES + AUX_EYELASH) * plane + center] = 6.0;
        // Moderate eyelash at (1, 7) -> sigmoid(0.0) == 0.5 -> 1.0 - 0.5 * 1.35 == 0.325 kept.
        let partial = 7 * w + 1;
        logits_26[(CLASSES + AUX_EYELASH) * plane + partial] = 0.0;

        let (soft_22, aux_22) = decode_face_parser_output(&[1, CLASSES, h, w], &logits_22)?;
        let (soft_26, aux_26) =
            decode_face_parser_output(&[1, CLASSES_WITH_AUX, h, w], &logits_26)?;
        assert!(aux_22.is_none());
        assert!(aux_26.is_some());

        // Center and 3x3 dilated neighbors (rad = (9/256).clamp(1, 2) = 1) must zero SOFT_FACE_SKIN.
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let idx = ((4 + dy) as usize) * w + (4 + dx) as usize;
                assert_eq!(soft_26[idx][SOFT_FACE_SKIN], 0, "dilated lash neighbor ({dx},{dy})");
                assert!(soft_22[idx][SOFT_FACE_SKIN] > 60);
            }
        }
        // Partial lash pixel (1, 7): SOFT_FACE_SKIN ~= 255 * 0.325 ~= 83.
        assert!(
            soft_26[partial][SOFT_FACE_SKIN].abs_diff(83) <= 1,
            "partial lash skin={}",
            soft_26[partial][SOFT_FACE_SKIN]
        );
        // Distant cheek pixel (0, 0) stays completely unattenuated.
        assert_eq!(soft_26[0][SOFT_FACE_SKIN], soft_22[0][SOFT_FACE_SKIN]);
        assert_eq!(soft_26[0][SOFT_FACE_SKIN], 255);

        // Eye white, iris, eyes, and all-face planes must be bit-exact with 22-ch decoding everywhere.
        for px in 0..plane {
            for part in [SOFT_EYE_WHITE, SOFT_IRIS, SOFT_EYES, SOFT_ALL_FACE] {
                assert_eq!(
                    soft_26[px][part], soft_22[px][part],
                    "plane {part} changed at pixel {px}"
                );
            }
        }
        Ok(())
    }
}
