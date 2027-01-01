//! Dense-beard protection from the optional, independent FaceParser sigmoid.
//! Keep the output local to its owner. A 22-class parser supplies no beard evidence.

use super::{resize_axis, BeardMask, MASK_BINARY_THRESHOLD};
use crate::parser::{FaceMask, AUX_BEARD};
use anyhow::{ensure, Context, Result};
use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::raster::{for_each_component, triangular_blur_u8};

const FEATHER_RADIUS: usize = 3;
const MIN_SIDE: usize = 5;

pub(super) fn project(
    face: &FaceMask,
    remaining: &mut usize,
    owner_weight: impl Fn(u32, u32) -> f32,
) -> Result<Option<BeardMask>> {
    let Some(aux) = face.aux_parts.as_deref() else {
        return Ok(None);
    };
    let (w, h) = (face.width as usize, face.height as usize);
    ensure!(
        w.checked_mul(h) == Some(aux.len()),
        "invalid face overlay dimensions"
    );
    if w.min(h) < MIN_SIDE || !aux.iter().any(|p| p[AUX_BEARD] >= MASK_BINARY_THRESHOLD) {
        return Ok(None);
    }

    // The auxiliary logit is independent of the face classes. Suppress the
    // sigmoid background before finding components, retaining the confident matte.
    let matte: Vec<u8> = aux
        .iter()
        .map(|p| {
            let m = p[AUX_BEARD];
            if m >= MASK_BINARY_THRESHOLD {
                m
            } else {
                0
            }
        })
        .collect();
    let blurred = triangular_blur_u8(&matte, w, h, FEATHER_RADIUS);
    let mut largest = 0;
    let mut bounds = [0; 4];
    for_each_component(&mut blurred.clone(), w, h, 0, |component, rect| {
        if component.len() > largest {
            largest = component.len();
            bounds = rect;
        }
    });
    let [l, t, r, b] = bounds;
    if r - l < MIN_SIDE || b - t < MIN_SIDE {
        return Ok(None);
    }

    let [ox, oy, side] = face.rect;
    let lo = |v: usize, size: usize| (v * side as usize / size) as u32;
    let hi = |v: usize, size: usize| (v * side as usize).div_ceil(size) as u32;
    let [x0, y0, x1, y1] = [lo(l, w), lo(t, h), hi(r, w), hi(b, h)];
    let len = ((x1 - x0) as usize)
        .checked_mul((y1 - y0) as usize)
        .context("beard mask ROI size overflow")?;
    let after = remaining
        .checked_sub(len)
        .context("fine mask ROI budget exceeded")?;
    let mut data = Vec::with_capacity(len);
    let at = |x: usize, y: usize| f32::from(blurred[y.clamp(t, b - 1) * w + x.clamp(l, r - 1)]);
    for y in y0..y1 {
        let (v0, v1, ty) = resize_axis(y, face.height, side);
        for x in x0..x1 {
            let (u0, u1, tx) = resize_axis(x, face.width, side);
            let coverage = bilinear_mix_f32(at(u0, v0), at(u1, v0), at(u0, v1), at(u1, v1), tx, ty);
            data.push((coverage * owner_weight(ox + x, oy + y)).round() as u8);
        }
    }
    if data.iter().all(|&m| m == 0) {
        return Ok(None);
    }
    *remaining = after;
    Ok(Some(BeardMask {
        rect: [ox + x0, oy + y0, ox + x1, oy + y1],
        data,
    }))
}
