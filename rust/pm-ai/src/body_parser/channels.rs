//! Calibrate and interpolate in float before quantizing the fused owner channels.
use super::{
    bilinear, goliath29, resize_axis, FineSemantic, LocalToneSemantic, PersonCrop,
    BACKGROUND_CHANNEL, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS,
};
use anyhow::{ensure, Result};

pub(super) fn sample_crop(
    crop: &PersonCrop,
    x: (usize, usize, f32),
    y: (usize, usize, f32),
    fine: &mut [f32; FineSemantic::COUNT],
) -> Result<[f32; LOCAL_TONE_SEMANTICS]> {
    let plane = crop.out_width as usize * crop.out_height as usize;
    ensure!(
        crop.logits.len() == goliath29::NUM_CLASSES * plane
            && crop.task_logits.len() == goliath29::TASK_LOGITS * plane,
        "body v5 crop is missing a logits head"
    );
    let sample = |data: &[f32], c| bilinear(data, crop.out_width as usize, plane, c, x, y);
    let mut result = [0.0; LOCAL_TONE_SEMANTICS];
    for (task, semantic) in [
        (goliath29::TASK_BODY_SKIN, LocalToneSemantic::BodySkin),
        (goliath29::TASK_CLOTHES, LocalToneSemantic::Clothes),
        (goliath29::TASK_HAIR, LocalToneSemantic::Hair),
        (goliath29::TASK_PERSON, LocalToneSemantic::WholePerson),
    ] {
        result[semantic as usize] = crop
            .calibration
            .probability(task, sample(&crop.task_logits, task))?;
    }
    let logits: [f32; goliath29::NUM_CLASSES] = std::array::from_fn(|c| sample(&crop.logits, c));
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "body v5 inverse semantic logits are not finite"
    );
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probs = logits.map(|v| (v - maximum).exp());
    let total: f32 = probs.iter().sum();
    let person = result[LocalToneSemantic::WholePerson as usize];
    for (channel, class) in fine.iter_mut().zip(goliath29::FINE_CLASSES) {
        *channel = (probs[class] / total).min(person);
    }
    let cloth = result[LocalToneSemantic::Clothes as usize];
    for (part, class) in [
        (FineSemantic::UpperCloth, goliath29::UPPER_CLOTH),
        (FineSemantic::LowerCloth, goliath29::LOWER_CLOTH),
    ] {
        fine[part as usize] = if logits[class] == maximum { cloth } else { 0.0 };
    }
    // Class 3 (goliath29::FACE_NECK) mixes face and neck; only the owned face parser may split it.
    result[LocalToneSemantic::Lips as usize] =
        (probs[goliath29::LOWER_LIP] + probs[goliath29::UPPER_LIP]) / total;
    result[LocalToneSemantic::Teeth as usize] =
        (probs[goliath29::LOWER_TEETH] + probs[goliath29::UPPER_TEETH]) / total;
    result[LocalToneSemantic::Mouth as usize] = probs[goliath29::MOUTH].iter().sum::<f32>() / total;
    result[LocalToneSemantic::OralCavity as usize] = probs[goliath29::ORAL_CAVITY] / total;
    Ok(result)
}

pub(super) fn sample_face(
    face: &crate::parser::FaceMask,
    x: u32,
    y: u32,
) -> [f32; crate::parser::SOFT_PARTS] {
    let (x0, x1, tx) = resize_axis(x, face.width, face.rect[2]);
    let (y0, y1, ty) = resize_axis(y, face.height, face.rect[2]);
    std::array::from_fn(|part| {
        let at = |xx: usize, yy: usize| {
            face.soft_parts[yy * face.width as usize + xx][part] as f32 / 255.0
        };
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        top + (bottom - top) * ty
    })
}

pub(super) fn merge_face(
    values: &mut [f32; LOCAL_TONE_SEMANTICS],
    parts: [f32; crate::parser::SOFT_PARTS],
    neck_owned: bool,
) {
    use crate::parser::*;
    let necklace_guard = (parts[SOFT_NECKLACE] * 2.5).clamp(0.0, 1.0);
    let neck = if neck_owned {
        (parts[SOFT_NECK] * (1.0 - necklace_guard)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    values[LocalToneSemantic::BodySkin as usize] =
        values[LocalToneSemantic::BodySkin as usize].max(neck);
    for (semantic, value) in [
        (LocalToneSemantic::FaceSkin, parts[SOFT_FACE_SKIN]),
        (LocalToneSemantic::NeckSkin, neck),
        (LocalToneSemantic::Brows, parts[SOFT_BROWS]),
        // Sclera + iris partition the eye aperture: keep the parser's additive SOFT_EYES so the
        // limbal ring stays at full weight instead of dipping to max(0.5, 0.5).
        (LocalToneSemantic::Eyes, parts[SOFT_EYES]),
        (LocalToneSemantic::EyeWhite, parts[SOFT_EYE_WHITE]),
        (LocalToneSemantic::Iris, parts[SOFT_IRIS]),
        (LocalToneSemantic::Lips, parts[SOFT_LIPS]),
        (LocalToneSemantic::Teeth, parts[SOFT_TEETH]),
        (
            LocalToneSemantic::Mouth,
            parts[SOFT_LIPS]
                .max(parts[SOFT_MOUTH])
                .max(parts[SOFT_TEETH]),
        ),
        (LocalToneSemantic::AllFace, parts[SOFT_ALL_FACE]),
        (LocalToneSemantic::OralCavity, parts[SOFT_ORAL_CAVITY]),
    ] {
        values[semantic as usize] = value;
    }
    values[LocalToneSemantic::Hair as usize] =
        values[LocalToneSemantic::Hair as usize].max(parts[SOFT_HAIR]);
    // Hats/hard head-wear and face-crop collars belong to the clothes semantic.
    values[LocalToneSemantic::Clothes as usize] = values[LocalToneSemantic::Clothes as usize]
        .max(parts[SOFT_HAT])
        .max(parts[SOFT_CLOTH]);
}

pub(super) fn finalize_pixel(values: &mut [f32; LOCAL_TONE_SEMANTICS]) -> Result<()> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "body v5 final mask contains non-finite coverage"
    );
    let person = values[LocalToneSemantic::WholePerson as usize].clamp(0.0, 1.0);
    for value in values.iter_mut() {
        *value = value.clamp(0.0, person);
    }
    values[LocalToneSemantic::AllSkin as usize] = values[LocalToneSemantic::BodySkin as usize]
        .max(values[LocalToneSemantic::FaceSkin as usize])
        .min(person);
    Ok(())
}

pub(super) fn quantize(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Compatibility overlay for callers with an already-quantized bank. The v5
/// analyzer uses ParsedPersons so it can fuse first and quantize only once.
pub fn compose_face_details(
    bank: &mut [u8],
    slot: usize,
    image_width: u32,
    image_height: u32,
    face: &crate::parser::FaceMask,
) {
    if slot >= LOCAL_TONE_PERSON_SLOTS
        || face.width == 0
        || face.height == 0
        || face.rect[2] == 0
        || pm_render_contract::semantics::Bank::new(
            bank,
            image_width as usize,
            image_height as usize,
        )
        .is_none()
        || face.soft_parts.len() != face.width as usize * face.height as usize
    {
        return;
    }
    for y in face.rect[1]..face.rect[1].saturating_add(face.rect[2]).min(image_height) {
        for x in face.rect[0]..face.rect[0].saturating_add(face.rect[2]).min(image_width) {
            let Some(base) = pm_render_contract::semantics::Bank::new(
                bank,
                image_width as usize,
                image_height as usize,
            )
            .and_then(|view| view.offset((y * image_width + x) as usize, slot)) else {
                continue;
            };
            let mut values = std::array::from_fn(|s| bank[base + s] as f32 / 255.0);
            merge_face(
                &mut values,
                sample_face(face, x - face.rect[0], y - face.rect[1]),
                true,
            );
            if finalize_pixel(&mut values).is_ok() {
                for (s, v) in values.into_iter().enumerate() {
                    if s != BACKGROUND_CHANNEL {
                        bank[base + s] = quantize(v);
                    }
                }
            }
        }
    }
}
