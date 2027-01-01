//! Pure geometry shared by the warp solvers and binary mask consumers.

use image::GrayImage;
pub(crate) use pm_render_contract::math::{lerp2, orient2d};

/// Warp falloff supports decreasing ranges. A near-zero span steps at edge0.
#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    const MIN_SPAN: f32 = 1e-6;
    let denom = edge1 - edge0;
    if denom.abs() < MIN_SPAN {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    pm_render_contract::math::smoothstep01((x - edge0) / denom)
}

/// Binary masks in the warp and inpaint paths use a strict mid-grey cutoff.
pub(crate) fn edt_sq_2d(mask: &GrayImage) -> Vec<f32> {
    let size = [mask.width() as usize, mask.height() as usize];
    pm_render_contract::raster::squared_distance_to_mask(mask.as_raw(), size, 1.0e18, |v| v > 127)
}
